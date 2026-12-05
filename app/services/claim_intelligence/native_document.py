"""Native evidence and a limited static-PDF scan-region adapter."""
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import io
import re

from PIL import Image

from app.schemas.document_extraction import Block, Box, Cell, Dimensions, Line, Table, Word
from app.services.claim_intelligence.extraction_process import ExtractionError
from app.services.claim_intelligence.image_preprocess import IDENTITY, check_image, compose, transform_box
from app.services.claim_intelligence.inspect_file import static_pdf_reader


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def source_pages(data, max_pages):
    if re.search(rb"/(?:E|#45)ncrypt\b", data):
        raise ExtractionError("encrypted_document")
    try:
        reader = static_pdf_reader(data)
        count = len(reader.pages)
    except Exception:
        raise ExtractionError("malformed_document") from None
    if not 0 < count <= max_pages:
        reader.close()
        raise ExtractionError("resource_limit")
    return reader


def source_dimensions(page):
    crop = page.cropbox
    width,height = float(crop.width),float(crop.height)
    if not 0 < width <= 4096 or not 0 < height <= 4096:
        raise ExtractionError("resource_limit")
    return Dimensions(width=width,height=height,units="pdf_points")


def native_lines(number, raw):
    blocks = []
    for bi, paragraph in enumerate(re.split(r"\n\s*\n", raw), 1):
        block = f"p{number}/native/b{bi}"
        lines = []
        for li, words in enumerate((line.split() for line in paragraph.splitlines()), 1):
            if words:
                line = f"{block}/l{li}"
                lines.append(Line(locator=line, words=[
                    Word(locator=f"{line}/w{wi}", text=word) for wi, word in enumerate(words,1)
                ]))
        if lines:
            blocks.append(Block(locator=block,method="native",lines=lines))
    return blocks


@dataclass(frozen=True)
class ScanRegion:
    obj: object
    box: Box

    def raster(self):
        width,height = int(self.obj["/Width"]),int(self.obj["/Height"])
        check_image(width,height)
        mode = {"/DeviceGray": "L", "/DeviceRGB": "RGB"}.get(str(self.obj.get("/ColorSpace")))
        if not mode or self.obj.get("/BitsPerComponent") != 8 or any(
            key in self.obj for key in ("/Decode", "/SMask", "/Mask", "/Filter")
        ):
            raise ExtractionError("renderer_unavailable")
        raw = self.obj.get_data()
        if len(raw) != width*height*len(mode):
            raise ExtractionError("malformed_document")
        box = self.box
        return Image.frombytes(mode,(width,height),raw), (
            (box.x1-box.x0)/width,0.,box.x0,0.,(box.y1-box.y0)/height,box.y0
        )


def inspect_marks(page, dimensions):
    """Only axis-aligned, unclipped image placements can bypass a full renderer."""
    contents = page.get_contents()
    if contents is None:
        return [], False, False, False
    resources = page.get("/Resources")
    xobjects = resources.get_object().get("/XObject", {}) if resources else {}
    if hasattr(xobjects, "get_object"):
        xobjects = xobjects.get_object()
    affine, stack, regions = IDENTITY, [], []
    unknown, hidden, graphics = False, False, False
    crop = page.cropbox
    for values,op in contents.operations:
        if op == b"q":
            stack.append(affine)
        elif op == b"Q":
            affine = stack.pop() if stack else IDENTITY
        elif op == b"cm":
            a,b,c,d,e,f = map(float, values)
            affine = compose(affine,(a,c,e,b,d,f))
        elif op == b"Do":
            resource = xobjects.get(values[0])
            shape = resource.get_object() if resource else {}
            origin = (1.,0.,-float(crop.left),0.,-1.,float(crop.top))
            a,b,_,c,d,_ = affine
            box = transform_box(compose(origin,affine),(0.,0.,1.,1.),dimensions.width,dimensions.height)
            if shape.get("/Subtype") == "/Image" and box and b == c == 0 and a > 0 and d > 0:
                if abs((box.x1-box.x0)-a) < 1e-6 and abs((box.y1-box.y0)-d) < 1e-6:
                    regions.append(ScanRegion(shape,box))
                else:
                    unknown = True
            else:
                unknown = True
        elif op == b"Tr" and values and int(values[0]) in (3,7):
            hidden = True
        elif op in (b"INLINE IMAGE",b"W",b"W*",b"sh",b"gs"):
            unknown = True
        elif op in (b"f",b"f*",b"B",b"B*",b"S",b"s"):
            graphics = True
    return regions,unknown,hidden,graphics


def visible_box(bounds, dimensions):
    return transform_box(IDENTITY, bounds, dimensions.width, dimensions.height)


def union_box(items):
    boxes = [item.box for item in items if item.box]
    if not boxes:
        return None
    return Box(x0=min(b.x0 for b in boxes),y0=min(b.y0 for b in boxes),
               x1=max(b.x1 for b in boxes),y1=max(b.y1 for b in boxes))


def mupdf_layout(page, number, dimensions):
    groups = {}
    for x0,y0,x1,y1,word,block,line,_ in page.get_text("words"):
        groups.setdefault(block, {}).setdefault(line, []).append((word,(x0,y0,x1,y1)))
    blocks = []
    for bi, lines in enumerate(groups.values(),1):
        prefix = f"p{number}/native/b{bi}"
        out = []
        for li, items in enumerate(lines.values(),1):
            loc = f"{prefix}/l{li}"
            words = [Word(locator=f"{loc}/w{wi}",text=word,box=visible_box(box,dimensions))
                     for wi,(word,box) in enumerate(items,1)]
            out.append(Line(locator=loc,words=words,box=union_box(words)))
        blocks.append(Block(locator=prefix,method="native",lines=out,box=union_box(out)))
    return blocks


def mupdf_tables(page, number, dimensions):
    # PyMuPDF 2.2 gates line detection on its optional layout analyzer by default.
    # Keep using vector rules, including on versions before the layout switch.
    try:
        finder = page.find_tables(use_layout=False)
    except TypeError as exc:
        if "unexpected keyword argument 'use_layout'" not in str(exc):
            raise
        finder = page.find_tables()
    results = []
    for idx, table in enumerate(finder.tables,1):
        bounds = visible_box(table.bbox, dimensions)
        if not bounds:
            continue
        values, cells = table.extract(), []
        locator = f"p{number}/native/t{idx}"
        for ri,row in enumerate(table.rows):
            for ci,cell in enumerate(row.cells):
                if cell is None:
                    continue
                text = values[ri][ci] if ri < len(values) and ci < len(values[ri]) else None
                cells.append(Cell(locator=f"{locator}/r{ri}/c{ci}",row=ri,column=ci,text=text,
                                  box=visible_box(cell,dimensions)))
        results.append(Table(locator=locator,box=bounds,cells=cells,uncertain=True))
    return results


def mupdf_raster(page, dpi):
    import pymupdf
    scale = dpi/72.
    # Crop size and rotation are reflected in page.rect.
    check_image(int(page.rect.width*scale)+2,int(page.rect.height*scale)+2)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),colorspace=pymupdf.csGRAY,alpha=False)
    check_image(pixmap.width,pixmap.height)
    derotate = page.derotation_matrix
    matrix = (derotate.a,derotate.c,derotate.e,derotate.b,derotate.d,derotate.f)
    mapping = compose(matrix,(1/scale,0,pixmap.x/scale,0,1/scale,pixmap.y/scale))
    return Image.frombytes("L",(pixmap.width,pixmap.height),pixmap.samples), mapping


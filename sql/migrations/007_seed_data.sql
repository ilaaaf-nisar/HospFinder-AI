-- AI HOSPITAL PROJECT
-- Migration 007: Medical speciality reference data

BEGIN;

INSERT INTO specialities (
    speciality_name,
    description,
    aliases
)
VALUES

-- 1. Primary care

(
    'General Medicine',
    'General medical assessment and treatment.',
    ARRAY[
        'general doctor',
        'general physician',
        'general medicine',
        'general practitioner',
        'gp'
    ]
),

(
    'Family Medicine',
    'Comprehensive primary healthcare for individuals and families.',
    ARRAY[
        'family doctor',
        'family physician',
        'family practitioner'
    ]
),

(
    'Internal Medicine',
    'Diagnosis and non-surgical treatment of adult medical conditions.',
    ARRAY[
        'internist',
        'internal medicine doctor',
        'internal medicine specialist'
    ]
),

-- 2. Cardiovascular specialities

(
    'Cardiology',
    'Diagnosis and treatment of heart and cardiovascular conditions.',
    ARRAY[
        'heart doctor',
        'heart specialist',
        'cardiologist',
        'cardiac specialist',
        'cardio'
    ]
),

(
    'Cardiothoracic Surgery',
    'Surgical treatment of conditions affecting the heart and chest.',
    ARRAY[
        'heart surgeon',
        'cardiac surgeon',
        'cardiothoracic surgeon',
        'cardiac surgery'
    ]
),

(
    'Vascular Surgery',
    'Surgical treatment of blood vessel disorders.',
    ARRAY[
        'vascular surgeon',
        'blood vessel surgeon',
        'vascular specialist'
    ]
),

-- 3. Neurological specialities

(
    'Neurology',
    'Diagnosis and treatment of nervous system disorders.',
    ARRAY[
        'neurologist',
        'nerve doctor',
        'nerve specialist',
        'neurology specialist'
    ]
),

(
    'Neurosurgery',
    'Surgical treatment of brain, spine and nervous system conditions.',
    ARRAY[
        'brain surgeon',
        'neurosurgeon',
        'neurological surgeon'
    ]
),

-- 4. Musculoskeletal specialities

(
    'Orthopaedics',
    'Diagnosis and treatment of bone, joint and musculoskeletal conditions.',
    ARRAY[
        'orthopedics',
        'orthopaedic doctor',
        'orthopedic doctor',
        'orthopedist',
        'bone doctor',
        'bone specialist',
        'joint specialist',
        'orthopaedic surgeon'
    ]
),

(
    'Rheumatology',
    'Diagnosis and treatment of autoimmune and inflammatory musculoskeletal disorders.',
    ARRAY[
        'rheumatologist',
        'rheumatology specialist'
    ]
),

(
    'Sports Medicine',
    'Assessment and treatment of sports-related injuries and conditions.',
    ARRAY[
        'sports doctor',
        'sports injury specialist',
        'sports physician'
    ]
),

-- 5. Respiratory specialities

(
    'Pulmonology',
    'Diagnosis and treatment of respiratory and lung disorders.',
    ARRAY[
        'lung doctor',
        'lung specialist',
        'pulmonologist',
        'respiratory medicine',
        'respiratory specialist',
        'chest physician'
    ]
),

-- 6. Digestive system

(
    'Gastroenterology',
    'Diagnosis and treatment of digestive system disorders.',
    ARRAY[
        'gastroenterologist',
        'stomach doctor',
        'stomach specialist',
        'digestive specialist',
        'gastro specialist',
        'gi specialist'
    ]
),

(
    'Hepatology',
    'Diagnosis and treatment of liver disorders.',
    ARRAY[
        'liver doctor',
        'liver specialist',
        'hepatologist'
    ]
),

(
    'Colorectal Surgery',
    'Surgical treatment of colon, rectal and anal conditions.',
    ARRAY[
        'colorectal surgeon',
        'colon surgeon',
        'proctologist'
    ]
),

-- 7. Kidney and urinary system

(
    'Nephrology',
    'Medical management of kidney diseases.',
    ARRAY[
        'nephrologist',
        'kidney doctor',
        'kidney specialist',
        'renal specialist'
    ]
),

(
    'Urology',
    'Treatment of urinary tract and male reproductive system disorders.',
    ARRAY[
        'urologist',
        'urinary specialist',
        'urology doctor'
    ]
),

-- 8. Hormonal and metabolic specialities

(
    'Endocrinology',
    'Diagnosis and treatment of hormonal and endocrine disorders.',
    ARRAY[
        'endocrinologist',
        'hormone doctor',
        'hormone specialist',
        'thyroid specialist',
        'diabetes specialist',
        'diabetologist'
    ]
),

-- 9. Skin specialities

(
    'Dermatology',
    'Diagnosis and treatment of skin, hair and nail disorders.',
    ARRAY[
        'dermatologist',
        'skin doctor',
        'skin specialist',
        'derma specialist'
    ]
),

-- 10. Eye and ENT specialities

(
    'Ophthalmology',
    'Medical and surgical treatment of eye disorders.',
    ARRAY[
        'ophthalmologist',
        'eye doctor',
        'eye specialist',
        'eye surgeon'
    ]
),

(
    'Otolaryngology',
    'Diagnosis and treatment of ear, nose and throat disorders.',
    ARRAY[
        'ent',
        'ent doctor',
        'ent specialist',
        'ear nose throat doctor',
        'otolaryngologist',
        'otorhinolaryngology'
    ]
),

(
    'Audiology',
    'Assessment and rehabilitation of hearing and balance disorders.',
    ARRAY[
        'audiologist',
        'hearing specialist',
        'hearing assessment'
    ]
),

-- 11. Women and maternity care

(
    'Obstetrics and Gynaecology',
    'Medical and surgical care relating to pregnancy and female reproductive health.',
    ARRAY[
        'obstetrics and gynecology',
        'gynaecology',
        'gynecology',
        'gynaecologist',
        'gynecologist',
        'obstetrician',
        'obgyn',
        'ob-gyn',
        'maternity doctor'
    ]
),

(
    'Reproductive Medicine',
    'Assessment and treatment of fertility and reproductive disorders.',
    ARRAY[
        'fertility specialist',
        'fertility doctor',
        'ivf specialist',
        'reproductive specialist'
    ]
),

-- 12. Children and newborn care

(
    'Paediatrics',
    'Medical care of infants, children and adolescents.',
    ARRAY[
        'pediatrics',
        'paediatrician',
        'pediatrician',
        'child doctor',
        'child specialist',
        'children doctor'
    ]
),

(
    'Neonatology',
    'Specialized medical care for newborn infants.',
    ARRAY[
        'neonatologist',
        'newborn specialist',
        'newborn doctor'
    ]
),

-- 13. Cancer and blood disorders

(
    'Medical Oncology',
    'Medical treatment and management of cancer.',
    ARRAY[
        'medical oncologist',
        'chemotherapy specialist'
    ]
),

(
    'Radiation Oncology',
    'Treatment of cancer using therapeutic radiation.',
    ARRAY[
        'radiation oncologist',
        'radiotherapy specialist'
    ]
),

(
    'Surgical Oncology',
    'Surgical management of cancer.',
    ARRAY[
        'surgical oncologist',
        'cancer surgeon',
        'tumour surgeon'
    ]
),

(
    'Haematology',
    'Diagnosis and treatment of blood disorders.',
    ARRAY[
        'hematology',
        'haematologist',
        'hematologist',
        'blood doctor',
        'blood specialist'
    ]
),

-- 14. Mental health

(
    'Psychiatry',
    'Medical assessment and treatment of mental health disorders.',
    ARRAY[
        'psychiatrist',
        'mental health doctor',
        'psychiatric specialist'
    ]
),

(
    'Clinical Psychology',
    'Psychological assessment and therapeutic interventions.',
    ARRAY[
        'clinical psychologist',
        'psychologist',
        'psychological therapy'
    ]
),

-- 15. Dental specialities

(
    'Dentistry',
    'General oral and dental healthcare.',
    ARRAY[
        'dentist',
        'dental doctor',
        'teeth doctor',
        'dental specialist',
        'general dentistry'
    ]
),

(
    'Orthodontics',
    'Correction of dental alignment and bite abnormalities.',
    ARRAY[
        'orthodontist',
        'braces specialist',
        'teeth alignment specialist'
    ]
),

(
    'Endodontics',
    'Treatment of dental pulp and root canal conditions.',
    ARRAY[
        'endodontist',
        'root canal specialist'
    ]
),

(
    'Periodontics',
    'Treatment of gum and supporting dental tissue disorders.',
    ARRAY[
        'periodontist',
        'gum specialist',
        'gum doctor'
    ]
),

(
    'Oral and Maxillofacial Surgery',
    'Surgical treatment of oral, jaw and facial conditions.',
    ARRAY[
        'oral surgeon',
        'jaw surgeon',
        'maxillofacial surgeon'
    ]
),

(
    'Prosthodontics',
    'Restoration and replacement of missing or damaged teeth.',
    ARRAY[
        'prosthodontist',
        'dental prosthetics specialist'
    ]
),

-- 16. Surgical specialities

(
    'General Surgery',
    'Surgical management of a range of general medical conditions.',
    ARRAY[
        'general surgeon',
        'general surgical specialist'
    ]
),

(
    'Plastic and Reconstructive Surgery',
    'Reconstructive and aesthetic surgical procedures.',
    ARRAY[
        'plastic surgeon',
        'reconstructive surgeon',
        'cosmetic surgeon',
        'plastic surgery'
    ]
),

(
    'Bariatric Surgery',
    'Surgical treatment of eligible patients with obesity.',
    ARRAY[
        'bariatric surgeon',
        'weight loss surgeon',
        'obesity surgeon'
    ]
),

-- 17. Emergency and critical care

(
    'Emergency Medicine',
    'Immediate assessment and treatment of acute medical emergencies.',
    ARRAY[
        'emergency department',
        'emergency room',
        'emergency doctor',
        'er',
        'a&e'
    ]
),

(
    'Critical Care Medicine',
    'Management of critically ill patients requiring intensive care.',
    ARRAY[
        'critical care',
        'intensive care',
        'icu',
        'intensivist'
    ]
),

(
    'Anaesthesiology',
    'Anaesthesia and perioperative medical care.',
    ARRAY[
        'anesthesiology',
        'anaesthesiologist',
        'anesthesiologist',
        'anaesthesia',
        'anesthesia'
    ]
),

-- 18. Rehabilitation

(
    'Physical Medicine and Rehabilitation',
    'Medical management of functional impairment and rehabilitation.',
    ARRAY[
        'rehabilitation medicine',
        'rehabilitation physician',
        'physiatrist',
        'pmr'
    ]
),

(
    'Physiotherapy',
    'Physical rehabilitation and improvement of movement and function.',
    ARRAY[
        'physiotherapist',
        'physical therapist',
        'physical therapy'
    ]
),

(
    'Occupational Therapy',
    'Rehabilitation supporting daily activities and functional independence.',
    ARRAY[
        'occupational therapist',
        'occupational rehabilitation'
    ]
),

(
    'Speech and Language Therapy',
    'Assessment and treatment of speech, language and swallowing disorders.',
    ARRAY[
        'speech therapist',
        'speech therapy',
        'speech language pathologist'
    ]
),

-- 19. Diagnostic specialities

(
    'Radiology',
    'Diagnostic medical imaging and interpretation.',
    ARRAY[
        'radiologist',
        'diagnostic imaging',
        'medical imaging'
    ]
),

(
    'Interventional Radiology',
    'Image-guided minimally invasive medical procedures.',
    ARRAY[
        'interventional radiologist',
        'image guided intervention'
    ]
),

(
    'Pathology',
    'Laboratory and tissue-based diagnosis of disease.',
    ARRAY[
        'pathologist',
        'laboratory medicine',
        'clinical pathology'
    ]
),

(
    'Nuclear Medicine',
    'Diagnostic and therapeutic use of radiopharmaceuticals.',
    ARRAY[
        'nuclear medicine specialist',
        'nuclear medicine physician'
    ]
),

-- 20. Additional specialities

(
    'Infectious Diseases',
    'Diagnosis and treatment of infectious diseases.',
    ARRAY[
        'infectious disease specialist',
        'infectious disease doctor',
        'infection specialist'
    ]
),

(
    'Allergy and Immunology',
    'Diagnosis and treatment of allergic and immune system disorders.',
    ARRAY[
        'allergist',
        'allergy specialist',
        'immunologist',
        'clinical immunology'
    ]
),

(
    'Geriatrics',
    'Medical care of older adults.',
    ARRAY[
        'geriatrician',
        'elderly care specialist',
        'geriatric medicine'
    ]
),

(
    'Pain Medicine',
    'Assessment and management of acute and chronic pain.',
    ARRAY[
        'pain specialist',
        'pain management',
        'pain management doctor'
    ]
),

(
    'Sleep Medicine',
    'Diagnosis and treatment of sleep disorders.',
    ARRAY[
        'sleep specialist',
        'sleep doctor',
        'sleep physician'
    ]
),

(
    'Clinical Nutrition and Dietetics',
    'Clinical nutritional assessment and dietary interventions.',
    ARRAY[
        'dietitian',
        'dietician',
        'clinical nutritionist',
        'nutrition specialist',
        'clinical nutrition'
    ]
),

(
    'Palliative Care',
    'Supportive care focused on quality of life in serious illness.',
    ARRAY[
        'palliative medicine',
        'palliative care specialist'
    ]
)

ON CONFLICT (speciality_name)
DO NOTHING;

COMMIT;
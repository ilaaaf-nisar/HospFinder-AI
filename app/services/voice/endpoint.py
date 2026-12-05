"""Local microphone endpointing policy."""

class VoiceEndpoint:
    """Energy-based local endpointing with a preroll and sustained onset."""

    def __init__(self, trailing_silence, minimum_speech, *, onset_duration=0.18):
        if not 0.65 <= trailing_silence <= 5 or not 0.2 <= minimum_speech <= 4:
            raise ValueError("Use 0.65–5 seconds of trailing silence and 0.2–4 seconds of minimum speech.")
        self.trailing_silence = trailing_silence
        self.minimum_speech = minimum_speech
        if not .1 <= onset_duration <= .6:
            raise ValueError("Use 0.1–0.6 seconds for speech onset.")
        self.onset_duration = onset_duration
        self.onset = 0.0
        self.voiced = 0.0
        self.silence = 0.0
        self.started = False

    def observe(self, voiced, duration):
        if not self.started:
            self.onset = self.onset + duration if voiced else 0.0
            if self.onset >= self.onset_duration:
                self.started = True
                self.voiced = self.onset
        elif voiced:
            self.voiced += duration
            self.silence = 0.0
        else:
            self.silence += duration
            if self.silence >= self.trailing_silence:
                if self.voiced >= self.minimum_speech:
                    return True
                # Brief noise should neither complete recording nor latch the detector.
                self.onset = self.voiced = self.silence = 0.0
                self.started = False
        return False

"""Text-to-speech with pyttsx3 on one background worker thread (the UI never waits for speech).

pyttsx3/SAPI5 objects must be created and used in the same thread, and on Windows that thread
needs COM initialised, so a single daemon thread owns the engine and reads words from a queue.
"""
import queue
import threading


class Speaker:
    def __init__(self, rate=160):
        self.q = queue.Queue()
        self.rate = rate
        self.error = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            try:
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                pass
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
        except Exception as e:  # no TTS available: keep the app running
            self.error = repr(e)
            return
        while True:
            item = self.q.get()
            try:
                if isinstance(item, tuple) and item[0] == "file":
                    engine.save_to_file(item[1], item[2])
                else:
                    engine.say(item)
                engine.runAndWait()
            except Exception as e:
                self.error = repr(e)

    def say(self, text):
        self.q.put(text)

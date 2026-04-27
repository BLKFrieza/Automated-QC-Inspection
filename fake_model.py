class FakeBoxes:
    def __init__(self):
        import numpy as np
        self.xyxy = FakeTensor([[50, 50, 200, 200], [220, 80, 320, 180]])
        self.conf = FakeTensor([0.95, 0.82])
        self.cls = FakeTensor([0, 1])


class FakeTensor:
    def __init__(self, data):
        import numpy as np
        self.data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class FakeResult:
    def __init__(self):
        self.boxes = FakeBoxes()


class FakeYOLO:
    def __init__(self):
        self.names = {
            0: "bolt",
            1: "corrosion"
        }

    def predict(self, source, conf=0.5, iou=0.45, imgsz=640, verbose=False):
        return [FakeResult()]
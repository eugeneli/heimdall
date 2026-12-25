"""Our own title bar on Windows. The window keeps its native frame styles, so Windows still draws the shadow and the rounded
corners, snaps it to the screen's edges, maximises it on a double-click and minimises it from the taskbar; only the frame's
own area is taken away (WM_NCCALCSIZE), and the header tells Windows where the window can be dragged (WM_NCHITTEST)."""
import ctypes, ctypes.wintypes as W
from PySide6.QtCore import QAbstractNativeEventFilter, QPointF

HEAD = 56                                         # the header's height (Main.qml)
NCCALCSIZE, NCHITTEST = 0x83, 0x84
CLIENT, CAPTION, LEFT, RIGHT, TOP, TOPLEFT, TOPRIGHT, BOTTOM, BOTTOMLEFT, BOTTOMRIGHT = 1, 2, 10, 11, 12, 13, 14, 15, 16, 17
U, DWM = ctypes.windll.user32, ctypes.windll.dwmapi
U.GetWindowLongPtrW.restype = ctypes.c_ssize_t; U.GetWindowLongPtrW.argtypes = [W.HWND, ctypes.c_int]
U.SetWindowLongPtrW.restype = ctypes.c_ssize_t; U.SetWindowLongPtrW.argtypes = [W.HWND, ctypes.c_int, ctypes.c_ssize_t]


class MARGINS(ctypes.Structure): _fields_ = [("l", ctypes.c_int), ("r", ctypes.c_int), ("t", ctypes.c_int), ("b", ctypes.c_int)]


def can_drag(w, x, y):
    """is (x, y) of the window (device-independent pixels) a bare part of the header, which moves the window?"""
    if y >= HEAD: return False
    it, p = w.contentItem(), QPointF(x, y)
    while True:
        c = it.childAt(p.x(), p.y())
        if c is None: return True
        if c.property("isControl"): return False                              # buttons and the like
        p = c.mapFromItem(it, p); it = c


class Frame(QAbstractNativeEventFilter):
    def __init__(self, w):
        super().__init__(); self.w = w; self.hwnd = int(w.winId())
        s = U.GetWindowLongPtrW(self.hwnd, -16) | 0xC00000 | 0x40000 | 0x20000 | 0x10000 | 0x80000     # caption, thick frame, min, max, system menu
        U.SetWindowLongPtrW(self.hwnd, -16, s); U.SetWindowPos(self.hwnd, None, 0, 0, 0, 0, 0x27 | 0x10)  # frame changed; no move, size, order, focus
        try:
            DWM.DwmExtendFrameIntoClientArea(self.hwnd, ctypes.byref(MARGINS(1, 1, 1, 1)))        # the shadow
            DWM.DwmSetWindowAttribute(self.hwnd, 33, ctypes.byref(ctypes.c_int(2)), 4)             # rounded corners (Windows 11)
            DWM.DwmSetWindowAttribute(self.hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4)             # dark frame where Windows draws one
        except OSError: pass

    def _frame(self):
        dpi = U.GetDpiForWindow(self.hwnd); return U.GetSystemMetricsForDpi(32, dpi) + U.GetSystemMetricsForDpi(92, dpi)     # sizing frame + padding

    def nativeEventFilter(self, kind, message):
        if bytes(kind) != b"windows_generic_MSG": return False, 0
        m = W.MSG.from_address(int(message))
        if (m.hWnd or 0) != self.hwnd: return False, 0
        if m.message == NCCALCSIZE and m.wParam:
            if U.IsZoomed(self.hwnd):                                            # maximised: Windows puts the frame outside the screen
                r = W.RECT.from_address(m.lParam); f = self._frame(); r.left += f; r.top += f; r.right -= f; r.bottom -= f
            return True, 0                                                       # no frame: all of the window is ours
        if m.message == NCHITTEST:
            x, y = ctypes.c_short(m.lParam & 0xFFFF).value, ctypes.c_short((m.lParam >> 16) & 0xFFFF).value; r = W.RECT(); U.GetWindowRect(self.hwnd, ctypes.byref(r))
            if U.IsZoomed(self.hwnd): r.left += self._frame(); r.top += self._frame()      # its picture starts inside the frame, see above
            else:
                b = self._frame(); l, t, rt, bt = x < r.left + b, y < r.top + b, x >= r.right - b, y >= r.bottom - b
                e = {(1, 1, 0, 0): TOPLEFT, (0, 1, 1, 0): TOPRIGHT, (1, 0, 0, 1): BOTTOMLEFT, (0, 0, 1, 1): BOTTOMRIGHT, (1, 0, 0, 0): LEFT, (0, 0, 1, 0): RIGHT, (0, 1, 0, 0): TOP, (0, 0, 0, 1): BOTTOM}.get((l, t, rt, bt))
                if e: return True, e
            d = self.w.devicePixelRatio()
            return True, CAPTION if can_drag(self.w, (x - r.left) / d, (y - r.top) / d) else CLIENT
        return False, 0

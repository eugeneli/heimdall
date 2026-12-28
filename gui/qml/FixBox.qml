import QtQuick

// the box of the fix tool on one of the two pictures: draw it, move it, change its size, or click a face
Item {
    id: o; anchors.fill: parent; clip: true; visible: st === "draw" || st === "make"
    readonly property string st: Fixer.info.state
    property string mode: ""; property real px: 0; property real py: 0; property rect from; property rect now       // shares of the picture
    readonly property rect shown: mode ? now : Qt.rect(Fixer.box.x, Fixer.box.y, Fixer.box.w, Fixer.box.h)
    readonly property bool some: mode ? now.width > 0 : Fixer.box.ok
    function sx(v) { return (v - root.cx) * root.zoom * width + width / 2 }
    function sy(v) { return (v - root.cy) * root.zoom * height + height / 2 }
    function vx(x) { return (x - width / 2) / root.zoom / width + root.cx }
    function vy(y) { return (y - height / 2) / root.zoom / height + root.cy }
    function hit(x, y) {                                                     // what is under the pointer
        if (!some) return "new"
        const l = sx(shown.x), t = sy(shown.y), r = sx(shown.x + shown.width), b = sy(shown.y + shown.height), k = 9
        if (x < l - k || x > r + k || y < t - k || y > b + k) return "new"
        const h = Math.abs(x - l) < k ? "l" : Math.abs(x - r) < k ? "r" : "", v = Math.abs(y - t) < k ? "t" : Math.abs(y - b) < k ? "b" : ""
        return h + v || (x > l && x < r && y > t && y < b ? "move" : "new")
    }
    Repeater {
        model: Fixer.faceList
        Rectangle {
            visible: !o.mode; x: o.sx(modelData.x); y: o.sy(modelData.y); width: modelData.w * root.zoom * o.width; height: modelData.h * root.zoom * o.height
            color: "transparent"; radius: 4; border.width: 1; border.color: "#c0ffffff"
        }
    }
    Rectangle {
        visible: o.some; x: o.sx(o.shown.x); y: o.sy(o.shown.y); width: o.shown.width * root.zoom * o.width; height: o.shown.height * root.zoom * o.height
        color: "transparent"; border.width: 2; border.color: Theme.accent
        Repeater {
            model: o.st === "draw" ? 4 : 0
            Rectangle { width: 12; height: 12; radius: 6; color: Theme.accent; x: index % 2 ? parent.width - 7 : -5; y: index > 1 ? parent.height - 7 : -5 }
        }
    }
    MouseArea {
        id: a; anchors.fill: parent; enabled: o.st === "draw"; hoverEnabled: true; preventStealing: true
        property string over: "new"
        cursorShape: over === "move" ? Qt.SizeAllCursor : over === "l" || over === "r" ? Qt.SizeHorCursor : over === "t" || over === "b" ? Qt.SizeVerCursor : over === "lt" || over === "rb" ? Qt.SizeFDiagCursor : over === "rt" || over === "lb" ? Qt.SizeBDiagCursor : Qt.CrossCursor
        onWheel: e => e.accepted = false                                     // zooms the picture below
        onPressed: e => { Player.pause(); root.contentItem.forceActiveFocus(); o.px = o.vx(e.x); o.py = o.vy(e.y); o.from = o.shown; const h = o.hit(e.x, e.y); o.now = h === "new" ? Qt.rect(o.px, o.py, 0, 0) : o.shown; o.mode = h }
        onPositionChanged: e => {
            if (!pressed) { over = o.hit(e.x, e.y); return }
            const c = v => Math.max(0, Math.min(1, v)), x = c(o.vx(e.x)), y = c(o.vy(e.y)), f = o.from, dx = o.vx(e.x) - o.px, dy = o.vy(e.y) - o.py
            if (o.mode === "new") o.now = Qt.rect(Math.min(x, o.px), Math.min(y, o.py), Math.abs(x - o.px), Math.abs(y - o.py))
            else if (o.mode === "move") o.now = Qt.rect(f.x + dx, f.y + dy, f.width, f.height)
            else {
                let l = f.x, t = f.y, r = f.x + f.width, b = f.y + f.height
                if (o.mode.includes("l")) l = Math.min(x, r - .01); if (o.mode.includes("r")) r = Math.max(x, l + .01)
                if (o.mode.includes("t")) t = Math.min(y, b - .01); if (o.mode.includes("b")) b = Math.max(y, t + .01)
                o.now = Qt.rect(l, t, r - l, b - t)
            }
        }
        onReleased: e => {
            const m = o.mode, n = o.now, big = n.width * root.zoom * o.width > 8 && n.height * root.zoom * o.height > 8; o.mode = ""
            if (m === "new" && !big) {
                const L = Fixer.faceList
                for (let i = 0; i < L.length; i++) if (o.px >= L[i].x && o.px <= L[i].x + L[i].w && o.py >= L[i].y && o.py <= L[i].y + L[i].h) { Fixer.pickFace(i); return }
            } else if (m === "new" || n.x !== o.from.x || n.y !== o.from.y || n.width !== o.from.width || n.height !== o.from.height) Fixer.setBox(n.x, n.y, n.width, n.height)
        }
        onCanceled: o.mode = ""
    }
}

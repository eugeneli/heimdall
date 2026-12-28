import QtQuick
import Upscaler

// the versions of a fix, in sync, zoomed in on the area: the original and the chosen one large, all of them in a row below
Item {
    id: k; focus: visible
    readonly property var f: Fixer.info
    property int count: 0; property real shape: 1.33                         // set once per comparison: the panes must not be built again by a click
    function fill() { if (visible && f.names.length) { if (!count) { shape = f.aspect; count = f.names.length; forceActiveFocus() } } else count = 0 }
    onVisibleChanged: fill()
    onFChanged: fill()
    Keys.onPressed: e => {
        e.accepted = true
        if (e.key === Qt.Key_Escape) Fixer.cancel()
        else if (e.key === Qt.Key_Space) Loop.toggle()
        else if (e.key === Qt.Key_Comma || e.key === Qt.Key_Period) Loop.step(e.key === Qt.Key_Comma ? -1 : 1)
        else if (e.key === Qt.Key_Return || e.key === Qt.Key_Enter) Fixer.use()
        else if (e.key === Qt.Key_Left || e.key === Qt.Key_Right) Fixer.choose(f.picked + (e.key === Qt.Key_Left ? -1 : 1))
        else if (e.key >= Qt.Key_1 && e.key <= Qt.Key_4) Fixer.choose(e.key - Qt.Key_1)
        else e.accepted = false
    }
    MouseArea { anchors.fill: parent; hoverEnabled: true; onWheel: e => e.accepted = true }

    component View: Rectangle {
        id: v; property int slot; color: "#60000000"
        VideoPane { anchors.fill: parent; tiny: v.slot > 0; Component.onCompleted: Fixer.attach(v.slot, this) }
    }
    Label { x: 20; y: 2; text: "Pick the best"; font.pixelSize: 18; font.weight: Font.DemiBold }
    Label { anchors.right: parent.right; anchors.rightMargin: 20; y: 5; text: k.f.when; color: Theme.dim }

    Item {
        id: all; y: 36; width: parent.width; height: foot.y - y - 12
        readonly property int n: k.f.original ? 2 : 1
        readonly property real sh: Math.min(height * .22, 150, ((width - 40 - 14 * (k.count - 1)) / Math.max(1, k.count)) / k.shape)       // a small one
        readonly property real bh: Math.min(height - sh - 20, (width - 2 * (n - 1)) / n / k.shape); readonly property real bw: bh * k.shape
        readonly property real x0: (width - n * bw - 2 * (n - 1)) / 2; readonly property real y0: (height - bh - 20 - sh) / 2
        Repeater {
            model: k.count ? all.n : 0
            View {
                slot: index === all.n - 1 ? -1 : 0; x: Math.round(all.x0 + index * (all.bw + 2)); y: Math.round(all.y0); width: Math.round(all.bw); height: Math.round(all.bh)
                Tag { text: parent.slot ? k.f.names[k.f.picked] || "" : "Original" }
            }
        }
        Row {
            id: small; spacing: 14; anchors.horizontalCenter: parent.horizontalCenter; y: Math.round(all.y0 + all.bh + 16)
            Repeater {
                model: k.count
                View {
                    id: s; slot: index + 1; readonly property bool on: k.f.picked === index; width: Math.round(all.sh * k.shape); height: Math.round(all.sh)
                    Rectangle { anchors.fill: parent; anchors.margins: -3; color: "transparent"; radius: 4; border.width: 3; border.color: s.on ? Theme.accent : m.containsMouse ? "#80ffffff" : "transparent" }
                    Rectangle {
                        x: 7; anchors.bottom: parent.bottom; anchors.bottomMargin: 7; radius: 13; height: 26; width: Math.min(t.implicitWidth + 22, parent.width - 14); color: s.on ? Theme.accent : Theme.shade
                        Label { id: t; anchors.centerIn: parent; text: k.f.names[index] || ""; font.weight: Font.DemiBold; color: s.on ? Theme.accentInk : Theme.text; elide: Text.ElideRight; width: Math.min(implicitWidth, parent.width - 12) }
                    }
                    Accessible.role: Accessible.Button; Accessible.name: k.f.names[index] || ""; Accessible.onPressAction: Fixer.choose(index)
                    MouseArea { id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onContainsMouseChanged: { if (containsMouse && k.f.tips[index]) root.showTip(s, k.f.tips[index], 500); else root.hideTip(s) } onClicked: Fixer.choose(index); onDoubleClicked: { Fixer.choose(index); Fixer.use() } }
                }
            }
        }
    }
    Item {
        id: foot; x: 20; width: parent.width - 40; height: 44; anchors.bottom: parent.bottom; anchors.bottomMargin: 14
        Row {
            id: keys; x: -8; spacing: 4; height: parent.height
            Btn { icon: "left"; quiet: true; hint: "Previous frame (,)"; anchors.verticalCenter: parent.verticalCenter; onClicked: Loop.step(-1) }
            Btn { icon: Loop.playing ? "pause" : "play"; quiet: true; hint: Loop.playing ? "Pause (Space)" : "Play (Space)"; anchors.verticalCenter: parent.verticalCenter; onClicked: Loop.toggle() }
            Btn { icon: "right"; quiet: true; hint: "Next frame (.)"; anchors.verticalCenter: parent.verticalCenter; onClicked: Loop.step(1) }
            Label { leftPadding: 8; text: Loop.count ? "Frame " + (Loop.frame + 1) + " / " + Loop.count : ""; font.features: { "tnum": 1 } color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
        }
        Label { text: k.f.note; color: Theme.dim; elide: Text.ElideRight; horizontalAlignment: Text.AlignHCenter; anchors { left: keys.right; right: done.left; margins: 16; verticalCenter: parent.verticalCenter } }
        Row {
            id: done; spacing: 12; height: parent.height; anchors.right: parent.right
            Btn { text: "Cancel"; quiet: true; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.cancel() }
            Btn { text: k.f.use; primary: true; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.use() }
        }
    }
}

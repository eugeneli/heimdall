import QtQuick
import Upscaler

// the versions of a fix next to each other, in sync, zoomed in on the area
Rectangle {
    id: k; color: Theme.bg; focus: visible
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
        id: v; property int slot; property string tag; property bool on: false; property bool can: false
        color: "#0b0b0c"; radius: 6
        VideoPane { anchors.fill: parent; anchors.margins: 2; Component.onCompleted: Fixer.attach(v.slot, this) }
        Rectangle { anchors.fill: parent; color: "transparent"; radius: 6; border.width: 2; border.color: v.on ? Theme.accent : m.containsMouse && v.can ? "#6b6b70" : "#333336" }
        Rectangle { x: 9; y: 9; color: v.on ? Theme.accent : Theme.bg; radius: 5; height: 23; width: t.implicitWidth + 16; Label { id: t; anchors.centerIn: parent; text: v.tag; font.pixelSize: 12; color: v.on ? Theme.accentInk : Theme.text } }
        Accessible.role: Accessible.Button; Accessible.name: tag; Accessible.onPressAction: if (can) Fixer.choose(slot - 1)
        MouseArea { id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: v.can ? Qt.PointingHandCursor : Qt.ArrowCursor; onClicked: if (v.can) Fixer.choose(v.slot - 1); onDoubleClicked: if (v.can) { Fixer.choose(v.slot - 1); Fixer.use() } }
    }
    Label { x: 16; y: 18; text: "Pick the best"; font.pixelSize: 16; font.weight: Font.DemiBold }
    Label { anchors.right: parent.right; anchors.rightMargin: 16; y: 20; text: k.f.when; color: Theme.dim }

    Item {
        id: all; x: 16; y: 54; width: parent.width - 32; height: parent.height - y - 66
        readonly property int rows: k.count > 2 ? 2 : 1
        readonly property real gw: Math.min((width * (k.f.original ? .66 : 1) - 8) / 2, ((height - 8 * (rows - 1)) / rows) * k.shape)         // one version
        readonly property real ow: !k.f.original ? 0 : Math.min(width - 2 * gw - 8 - 14, (height - 34) * k.shape)                          // the original
        readonly property real x0: (width - ow - 14 - 2 * gw - 8) / 2
        Repeater {
            model: k.count && k.f.original ? 1 : 0
            View { slot: 0; tag: "Original"; x: all.x0; y: 0; width: all.ow; height: width / k.shape }
        }
        Label { x: all.x0; visible: k.f.original; y: all.ow / k.shape + 10; width: all.ow; text: k.f.note; color: Theme.dim; wrapMode: Text.Wrap; font.pixelSize: 12 }
        Repeater {
            model: k.count
            View {
                slot: index + 1; tag: k.f.names[index] || ""; can: true; on: k.f.picked === index
                x: all.x0 + all.ow + 14 + (index % 2) * (all.gw + 8); y: Math.floor(index / 2) * (height + 8); width: all.gw; height: width / k.shape
            }
        }
    }
    Row {
        spacing: 8; anchors { horizontalCenter: parent.horizontalCenter; bottom: parent.bottom; bottomMargin: 18 }
        Btn { icon: "left"; hint: "Previous frame (,)"; onClicked: Loop.step(-1) }
        Btn { width: 84; text: Loop.playing ? "Pause" : "Play"; icon: Loop.playing ? "pause" : "play"; hint: Loop.playing ? "Pause (Space)" : "Play (Space)"; onClicked: Loop.toggle() }
        Btn { icon: "right"; hint: "Next frame (.)"; onClicked: Loop.step(1) }
    }
    Label { x: 16; anchors.bottom: parent.bottom; anchors.bottomMargin: 26; text: Loop.count ? "Frame " + (Loop.frame + 1) + " / " + Loop.count : ""; color: Theme.dim; font.pixelSize: 12 }
    Row {
        spacing: 8; anchors { right: parent.right; rightMargin: 16; bottom: parent.bottom; bottomMargin: 18 }
        Btn { text: "Cancel"; onClicked: Fixer.cancel() }
        Btn { text: k.f.use; primary: true; onClicked: Fixer.use() }
    }
}

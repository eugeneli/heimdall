import QtQuick

// how much GPU memory the model may use: the bar is the whole card, gold what the chosen size needs, the knob the limit
Item {
    id: r; height: 48
    readonly property var v: App.limitInfo
    readonly property bool lit: qm.containsMouse || q.activeFocus
    readonly property string help: "The most GPU memory the model may use. Above the suggested limit, rendering can slow down or fail."
    onLitChanged: { if (lit) root.showTip(r, help, 0); else root.hideTip(r) }
    Row {
        spacing: 8; height: 20
        Rectangle { width: 6; height: 6; radius: 3; color: Theme.accent; visible: !!r.v.changed; anchors.verticalCenter: parent.verticalCenter }
        Label { text: "Memory limit"; color: r.v.changed ? Theme.accent : Theme.dim; anchors.verticalCenter: parent.verticalCenter }
        Rectangle {
            id: q; width: 17; height: 17; radius: 8.5; color: "transparent"; activeFocusOnTab: true; border.width: 1; border.color: r.lit ? Theme.accent : "#6b6b70"; anchors.verticalCenter: parent.verticalCenter
            property bool isControl: true
            Accessible.role: Accessible.StaticText; Accessible.name: "Memory limit: " + r.help
            Label { anchors.centerIn: parent; text: "?"; font.pixelSize: 11; color: r.lit ? Theme.accent : "#b9b9be" }
            MouseArea { id: qm; anchors.fill: parent; anchors.margins: -5; hoverEnabled: true; cursorShape: Qt.WhatsThisCursor }
        }
    }
    Label { text: r.v.text || ""; color: r.v.over ? Theme.amber : Theme.text; anchors.right: parent.right; height: 20; verticalAlignment: Text.AlignVCenter }
    Item {
        id: s; y: 26; width: parent.width; height: 24; activeFocusOnTab: true
        property bool isControl: true
        function at(gb) { return gb / r.v.total * width }
        Accessible.role: Accessible.Slider; Accessible.name: "Memory limit, " + (r.v.text || "")
        Rectangle { id: track; y: 9; width: parent.width; height: 6; radius: 3; color: "#45454a" }
        Rectangle { y: 9; height: 6; radius: 3; width: s.at(r.v.value); color: r.v.over ? "#5c2a26" : "#4a3f2a" }      // up to the limit: dim gold (dim red past the safe limit)
        Rectangle { y: 9; height: 6; radius: 3; width: Math.min(s.at(r.v.need), s.width); color: r.v.need > r.v.start + .05 ? "#e8483c" : Theme.accent }      // red: the size needs more than the suggested limit
        Rectangle { y: 5; width: 2; height: 14; color: "#8d8d93"; x: s.at(r.v.start) - 1 }                // the suggested limit
        Rectangle { width: 16; height: 16; radius: 8; y: 4; x: Math.min(s.width - 16, s.at(r.v.value) - 8); color: "#ffffff"; border.width: s.activeFocus ? 3 : 0; border.color: Theme.accent }
        MouseArea {
            anchors.fill: parent; cursorShape: Qt.PointingHandCursor; preventStealing: true
            onPressed: e => { s.forceActiveFocus(); App.setLimit(e.x / s.width * r.v.total) }
            onPositionChanged: e => App.setLimit(e.x / s.width * r.v.total)
        }
        Keys.onLeftPressed: App.setLimit(r.v.value - .2)
        Keys.onRightPressed: App.setLimit(r.v.value + .2)
    }
}

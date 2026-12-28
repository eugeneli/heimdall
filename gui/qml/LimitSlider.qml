import QtQuick

// how much GPU memory the model may use: the bar is the whole card, gold what the chosen size needs, the knob the limit
Item {
    id: s; height: 34; activeFocusOnTab: true
    readonly property var v: App.limitInfo; readonly property bool isControl: true
    function at(gb) { return gb / v.total * width }
    Accessible.role: Accessible.Slider; Accessible.name: "Memory limit, " + (v.text || "")
    Rectangle { y: 14; width: parent.width; height: 6; radius: 3; color: Theme.track }
    Rectangle { y: 14; height: 6; radius: 3; width: s.at(s.v.value); color: s.v.over ? "#5c2a26" : "#4a3f2a" }      // up to the limit: dim gold (dim red past the safe limit)
    Rectangle { y: 14; height: 6; radius: 3; width: Math.min(s.at(s.v.need), s.width); color: s.v.need > s.v.start + .05 ? "#e8483c" : Theme.accent }      // red: the size needs more than the suggested limit
    Rectangle { y: 10; width: 2; height: 14; color: "#8d8d93"; x: s.at(s.v.start) - 1 }              // the suggested limit
    Rectangle { width: 16; height: 16; radius: 8; y: 9; x: Math.min(s.width - 16, s.at(s.v.value) - 8); color: "#ffffff"; border.width: s.activeFocus ? 3 : 0; border.color: Theme.accent }
    MouseArea {
        anchors.fill: parent; cursorShape: Qt.PointingHandCursor; preventStealing: true
        onPressed: e => { s.forceActiveFocus(); App.setLimit(e.x / s.width * s.v.total) }
        onPositionChanged: e => App.setLimit(e.x / s.width * s.v.total)
    }
    Keys.onLeftPressed: App.setLimit(v.value - .2)
    Keys.onRightPressed: App.setLimit(v.value + .2)
}

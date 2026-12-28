import QtQuick

// how loud the player is: drag, scroll or use the arrow keys
Item {
    id: v; width: 76; height: 32; activeFocusOnTab: true
    readonly property bool isControl: true
    onVisibleChanged: root.gone(this)
    readonly property real level: Player.muted ? 0 : Player.volume
    readonly property string percent: Math.round(level * 100) + "%"
    function at(x) { return (x - 6) / (width - 12) }
    Accessible.role: Accessible.Slider; Accessible.name: "Volume, " + percent
    Rectangle { x: 0; width: parent.width; height: 4; radius: 2; color: Theme.track; anchors.verticalCenter: parent.verticalCenter }
    Rectangle { width: v.level * v.width; height: 4; radius: 2; color: Theme.accent; anchors.verticalCenter: parent.verticalCenter }
    Rectangle { id: knob; width: 12; height: 12; radius: 6; x: v.level * (v.width - 12); color: "#ffffff"; visible: m.containsMouse || v.activeFocus; border.width: v.activeFocus ? 2 : 0; border.color: Theme.accent; anchors.verticalCenter: parent.verticalCenter }
    MouseArea {
        id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; preventStealing: true
        onPressed: e => { Player.setVolume(v.at(e.x)); root.showTip(v, v.percent, 0) }
        onPositionChanged: e => { if (pressed) { Player.setVolume(v.at(e.x)); root.showTip(v, v.percent, 0) } }
        onWheel: e => { Player.setVolume(v.level + (e.angleDelta.y > 0 ? .05 : -.05)); root.showTip(v, v.percent, 0) }
        onContainsMouseChanged: { if (containsMouse) root.showTip(v, v.percent, 500); else root.hideTip(v) }
    }
    Keys.onLeftPressed: Player.setVolume(level - .05)
    Keys.onRightPressed: Player.setVolume(level + .05)
}

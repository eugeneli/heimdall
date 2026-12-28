import QtQuick

// a setting in the row under the timeline: its name and what it is set to (gold if it isn't automatic); a click opens the choices
Rectangle {
    id: v; property string label; property string text; property bool changed: false
    readonly property bool isControl: true; readonly property bool lit: root.menuOwner === v
    signal clicked()
    onVisibleChanged: root.gone(this)
    width: Math.max(l.implicitWidth, t.implicitWidth) + 24; height: 50; radius: 9; activeFocusOnTab: true
    color: lit ? Theme.accent : m.containsMouse ? Theme.button : "transparent"
    border.width: activeFocus ? 1.5 : 0; border.color: Theme.accent
    Accessible.role: Accessible.ComboBox; Accessible.name: label + ", " + text; Accessible.onPressAction: clicked()
    Label { id: l; x: 12; y: 6; text: v.label; font.pixelSize: 13; color: v.lit ? "#b0241a08" : Theme.dim }
    Label { id: t; x: 12; y: 24; text: v.text; font.pixelSize: 15; font.weight: Font.DemiBold; color: v.lit ? Theme.accentInk : v.changed ? Theme.accentHover : Theme.text }
    MouseArea { id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: v.clicked() }
    Keys.onReturnPressed: clicked()
    Keys.onSpacePressed: clicked()
    Keys.onDownPressed: clicked()
    Keys.onUpPressed: clicked()
}

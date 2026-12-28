import QtQuick

Rectangle {
    id: b
    property string text; property string icon; property string hint
    property bool primary: false; property bool on: false; property bool quiet: false; property bool active: true
    property color fill: Theme.button
    readonly property bool isControl: true
    signal clicked()
    implicitHeight: 32; implicitWidth: text ? row.implicitWidth + 24 : 34; radius: 7; activeFocusOnTab: active || activeFocus
    color: !active ? (quiet ? "transparent" : "#202022") : primary ? (m.containsMouse ? Theme.accentHover : Theme.accent) : m.containsMouse ? Theme.buttonHover : quiet ? "transparent" : fill
    border.width: activeFocus || on ? 1 : 0; border.color: primary ? "#ffffff" : Theme.accent
    Accessible.role: Accessible.Button; Accessible.name: text || hint; Accessible.onPressAction: if (active) clicked()
    Row {
        id: row; anchors.centerIn: parent; spacing: 7; opacity: b.active ? 1 : 0.45
        Pic { visible: b.icon !== ""; name: b.icon || "check"; tone: b.primary && b.active ? "_ink" : ""; anchors.verticalCenter: parent.verticalCenter }
        Label { visible: b.text !== ""; text: b.text; color: b.primary && b.active ? Theme.accentInk : Theme.text; font.weight: b.primary ? Font.DemiBold : Font.Normal; anchors.verticalCenter: parent.verticalCenter }
    }
    MouseArea {
        id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: b.active ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: if (b.active) { root.hideTip(b); b.clicked() }
        onContainsMouseChanged: if (b.hint) { if (containsMouse) root.showTip(b, b.hint, 500); else root.hideTip(b) }
    }
    Keys.onReturnPressed: if (active) clicked()
    Keys.onSpacePressed: if (active) clicked()
}

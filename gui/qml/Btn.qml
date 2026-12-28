import QtQuick

Rectangle {
    id: b
    property string text; property string icon; property string hint
    property bool primary: false; property bool on: false; property bool quiet: false; property bool active: true
    property color ink: Theme.text
    readonly property bool isControl: true
    signal clicked()
    onVisibleChanged: root.gone(this)
    implicitHeight: primary && text ? 42 : 34; implicitWidth: text ? row.implicitWidth + (primary ? 48 : quiet ? 20 : 28) : 34; radius: primary || !quiet ? height / 2 : 8; activeFocusOnTab: active || activeFocus
    color: !active ? (quiet ? "transparent" : "#12ffffff") : primary ? (m.containsMouse ? Theme.accentHover : Theme.accent) : m.containsMouse ? (on ? "#80e2b04a" : Theme.buttonHover) : on ? "#59e2b04a" : quiet ? "transparent" : Theme.button
    border.width: activeFocus ? 1.5 : 0; border.color: primary ? "#ffffff" : Theme.accent
    Accessible.role: Accessible.Button; Accessible.name: text || hint; Accessible.onPressAction: if (active) clicked()
    Row {
        id: row; anchors.centerIn: parent; spacing: 7; opacity: b.active ? 1 : 0.45
        Pic { visible: b.icon !== ""; name: b.icon || "check"; px: 20; anchors.verticalCenter: parent.verticalCenter }
        Label { visible: b.text !== ""; text: b.text; color: b.primary && b.active ? Theme.accentInk : b.ink; font.pixelSize: 15; font.weight: b.primary ? Font.DemiBold : Font.Normal; anchors.verticalCenter: parent.verticalCenter }
    }
    MouseArea {
        id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: b.active ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: if (b.active) { root.hideTip(b); b.clicked() }
        onContainsMouseChanged: if (b.hint) { if (containsMouse) root.showTip(b, b.hint, 500); else root.hideTip(b) }
    }
    Keys.onReturnPressed: if (active) clicked()
    Keys.onSpacePressed: if (active) clicked()
}

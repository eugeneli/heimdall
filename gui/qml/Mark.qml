import QtQuick

// the (?) after a setting's name: explains it, above its row, while the mouse is on it or it has the focus
Rectangle {
    id: q; property Item row; property string label; property string help
    readonly property bool isControl: true; readonly property bool lit: m.containsMouse || activeFocus
    width: 17; height: 17; radius: 8.5; color: "transparent"; activeFocusOnTab: true; border.width: 1; border.color: lit ? Theme.accent : "#6b6b70"; anchors.verticalCenter: parent.verticalCenter
    onLitChanged: { if (lit) root.showTip(row, help, 0); else root.hideTip(row) }
    Accessible.role: Accessible.StaticText; Accessible.name: label + ": " + help
    Label { anchors.centerIn: parent; text: "?"; font.pixelSize: 11; color: q.lit ? Theme.accent : "#b9b9be" }
    MouseArea { id: m; anchors.fill: parent; anchors.margins: -5; hoverEnabled: true; cursorShape: Qt.WhatsThisCursor }
}

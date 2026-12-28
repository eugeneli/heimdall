import QtQuick

// a question in the middle of the window; everything behind it is out of reach
Rectangle {
    id: a; property string title; property string text; default property alias buttons: row.data
    property bool isControl: true                                  // (not a place to drag the window: gui/frame.py)
    z: 65; visible: false; anchors.fill: parent; color: "#b0000000"
    property bool firm: false                                      // (it is decided already)
    Keys.onEscapePressed: if (!firm) visible = false
    MouseArea { anchors.fill: parent; hoverEnabled: true; onWheel: e => e.accepted = true }
    Rectangle {
        anchors.centerIn: parent; width: 440; height: c.height + 44; radius: 10; color: Theme.panel; border.width: 1; border.color: Theme.edge
        Column {
            id: c; x: 22; y: 22; width: parent.width - 44; spacing: 14
            Label { text: a.title; font.pixelSize: 16; font.weight: Font.DemiBold }
            Label { text: a.text; color: Theme.dim; width: parent.width; wrapMode: Text.Wrap }
            Row { id: row; spacing: 8; anchors.right: parent.right }
        }
    }
}

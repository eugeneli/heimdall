import QtQuick

// a question in the middle of the window; everything behind it is out of reach
Rectangle {
    id: a; property string title; property string text; default property alias buttons: row.data
    property bool isControl: true                                  // (not a place to drag the window: gui/frame.py)
    z: 65; visible: false; anchors.fill: parent; color: "#b0000000"
    property bool firm: false                                      // (it is decided already)
    Keys.onEscapePressed: if (!firm) visible = false
    onVisibleChanged: root.gone(this)
    MouseArea { anchors.fill: parent; hoverEnabled: true; onWheel: e => e.accepted = true }
    Rectangle {
        anchors.centerIn: parent; width: 460; height: c.height + 48; radius: 14; color: Theme.panel
        Column {
            id: c; x: 24; y: 24; width: parent.width - 48; spacing: 14
            Label { text: a.title; font.pixelSize: 18; font.weight: Font.DemiBold }
            Label { text: a.text; color: Theme.dim; width: parent.width; wrapMode: Text.Wrap }
            Row { id: row; spacing: 8; anchors.right: parent.right }
        }
    }
}

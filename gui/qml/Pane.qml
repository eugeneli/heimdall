import QtQuick
import Upscaler

// one of the two pictures; both are zoomed and panned together (root.zoom, root.cx, root.cy)
Rectangle {
    id: p; color: "#0b0b0c"
    property string tag; property string paneName
    default property alias extra: over.data
    Item {
        anchors.fill: parent; clip: true
        VideoPane {
            objectName: p.paneName; width: Math.round(p.width * root.zoom); height: Math.round(p.height * root.zoom)
            x: Math.round(p.width / 2 - root.cx * width); y: Math.round(p.height / 2 - root.cy * height)
        }
    }
    Rectangle { anchors.fill: parent; anchors.margins: -5; radius: 11; color: "transparent"; border.width: 5; border.color: Theme.bg }     // rounded corners
    MouseArea {
        anchors.fill: parent; cursorShape: root.zoom > 1 ? (pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor) : Qt.ArrowCursor
        property real lx; property real ly
        onPressed: e => { lx = e.x; ly = e.y; root.contentItem.forceActiveFocus() }
        onPositionChanged: e => { root.look(root.cx - (e.x - lx) / p.width / root.zoom, root.cy - (e.y - ly) / p.height / root.zoom, root.zoom); lx = e.x; ly = e.y }
        onDoubleClicked: root.look(.5, .5, 1)
        onWheel: e => {                                                      // the point under the pointer stays where it is
            const z = Math.max(1, Math.min(12, root.zoom * Math.pow(1.2, e.angleDelta.y / 120))), u = e.x / p.width - .5, v = e.y / p.height - .5
            root.look(root.cx + u / root.zoom - u / z, root.cy + v / root.zoom - v / z, z)
        }
    }
    Item { id: over; anchors.fill: parent }
    Rectangle { x: 9; y: 9; color: Theme.bg; radius: 5; height: 23; width: t.implicitWidth + 16; Label { id: t; anchors.centerIn: parent; text: p.tag; font.pixelSize: 12 } }
}

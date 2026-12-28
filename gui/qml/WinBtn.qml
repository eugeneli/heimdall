import QtQuick

// minimise, maximise and close in our own title bar: full header height, no rounding, like Windows draws them
Rectangle {
    id: b
    property string icon; property string hint; property bool danger: false
    readonly property bool isControl: true
    signal clicked()
    width: 46; height: 48; color: m.containsMouse ? (danger ? (m.pressed ? "#94241a" : "#c42b1c") : (m.pressed ? "#40ffffff" : "#26ffffff")) : "transparent"
    Accessible.role: Accessible.Button; Accessible.name: hint; Accessible.onPressAction: clicked()
    Image { anchors.centerIn: parent; source: "../icons/" + b.icon + ".svg"; width: 10; height: 10; sourceSize: Qt.size(20, 20) }
    MouseArea {
        id: m; anchors.fill: parent; hoverEnabled: true
        onClicked: { root.hideTip(b); b.clicked() }
        onContainsMouseChanged: if (containsMouse) root.showTip(b, b.hint, 700); else root.hideTip(b)
    }
}

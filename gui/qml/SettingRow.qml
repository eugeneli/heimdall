import QtQuick

// label, (?) and dropdown of one setting; a dot and gold text mark one that differs from automatic
Item {
    id: r; height: 42
    property string key
    enabled: !Render.locked; opacity: enabled ? 1 : .5
    readonly property var s: { root.settingsTick; return App.setting(key) }
    Row {
        anchors.verticalCenter: parent.verticalCenter; spacing: 8
        Rectangle { width: 6; height: 6; radius: 3; color: Theme.accent; visible: r.s.changed; anchors.verticalCenter: parent.verticalCenter }
        Label { text: r.s.label; color: r.s.changed ? Theme.accent : Theme.text; anchors.verticalCenter: parent.verticalCenter }
        Mark { row: r; label: r.s.label; help: r.s.help }
    }
    Rectangle {
        id: d; width: 212; height: 32; radius: 7; anchors.right: parent.right; anchors.verticalCenter: parent.verticalCenter; activeFocusOnTab: true
        property bool isControl: true
        function open() { root.openMenu(d, r.s.options, r.s.index, i => App.choose(r.key, i)) }
        color: dm.containsMouse ? Theme.buttonHover : Theme.button
        border.width: 1; border.color: activeFocus || root.menuOwner === d ? Theme.accent : r.s.changed ? "#7a6330" : Theme.edge
        Accessible.role: Accessible.ComboBox; Accessible.name: r.s.label + ", " + r.s.text; Accessible.onPressAction: open()
        Label { text: r.s.text; elide: Text.ElideRight; anchors { left: parent.left; leftMargin: 10; right: c.left; rightMargin: 4; verticalCenter: parent.verticalCenter } }
        Pic { id: c; name: "down"; px: 16; anchors { right: parent.right; rightMargin: 8; verticalCenter: parent.verticalCenter } }
        MouseArea { id: dm; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: d.open() }
        Keys.onReturnPressed: open()
        Keys.onSpacePressed: open()
        Keys.onDownPressed: open()
    }
}

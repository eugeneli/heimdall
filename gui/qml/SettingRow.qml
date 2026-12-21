import QtQuick

// label, (?) and dropdown of one setting; a dot and blue text mark one that differs from automatic
Item {
    id: r; height: 42
    property string key
    enabled: !Render.locked; opacity: enabled ? 1 : .5
    readonly property var s: { root.settingsTick; return App.setting(key) }
    Row {
        anchors.verticalCenter: parent.verticalCenter; spacing: 8
        Rectangle { width: 6; height: 6; radius: 3; color: Theme.accent; visible: r.s.changed; anchors.verticalCenter: parent.verticalCenter }
        Label { text: r.s.label; color: r.s.changed ? Theme.accent : Theme.text; anchors.verticalCenter: parent.verticalCenter }
        Rectangle {
            id: q; width: 17; height: 17; radius: 8.5; color: "transparent"; activeFocusOnTab: true
            property bool isControl: true
            readonly property bool lit: qm.containsMouse || activeFocus
            border.width: 1; border.color: lit ? Theme.accent : "#6b6b70"; anchors.verticalCenter: parent.verticalCenter
            Accessible.role: Accessible.StaticText; Accessible.name: r.s.label + ": " + r.s.help
            Label { anchors.centerIn: parent; text: "?"; font.pixelSize: 11; color: q.lit ? Theme.accent : "#b9b9be" }
            MouseArea { id: qm; anchors.fill: parent; anchors.margins: -5; hoverEnabled: true; cursorShape: Qt.WhatsThisCursor }
            onLitChanged: { if (lit) root.showTip(r, r.s.help, 0); else root.hideTip(r) }
        }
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

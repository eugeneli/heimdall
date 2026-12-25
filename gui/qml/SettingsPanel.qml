import QtQuick

Rectangle {
    id: p; color: Theme.panel
    property bool advanced: false
    Rectangle { width: 1; height: parent.height; color: Theme.line }
    Flickable {
        id: f; anchors.fill: parent; anchors.leftMargin: 1; contentHeight: col.height + 34; clip: true; boundsBehavior: Flickable.StopAtBounds
        onContentYChanged: root.closeMenu()
        Connections {                                                        // the keyboard can't end up on something out of view
            target: root
            function onActiveFocusItemChanged() {
                const i = root.activeFocusItem; if (!i) return
                let q = i; while (q && q !== col) q = q.parent
                if (!q) return
                const y = i.mapToItem(f.contentItem, 0, 0).y
                if (y < f.contentY + 8) f.contentY = Math.max(0, y - 16)
                else if (y + i.height > f.contentY + f.height - 8) f.contentY = Math.min(Math.max(0, f.contentHeight - f.height), y + i.height + 16 - f.height)
            }
        }
        Column {
            id: col; x: 18; y: 16; width: f.width - 36
            Item {
                width: parent.width; height: 34
                Label { text: "Settings"; font.pixelSize: 16; font.weight: Font.DemiBold }
                Btn { icon: "close"; hint: "Close settings"; quiet: true; anchors.right: parent.right; anchors.rightMargin: -8; y: -6; onClicked: root.settingsOpen = false }
            }
            Label { visible: Render.locked; text: "Locked during a render. Cancel it to change settings."; color: Theme.amber; width: parent.width; wrapMode: Text.Wrap; bottomPadding: 8 }
            Repeater { model: App.basicKeys; SettingRow { key: modelData; width: col.width } }
            Item { width: 1; height: 10 }
            Rectangle {
                width: parent.width; color: Theme.box; radius: 8; height: facts.height + 22
                Column {
                    id: facts; x: 13; y: 11; width: parent.width - 26; spacing: 6
                    Item { width: parent.width; height: 18; Label { text: "Render time"; color: Theme.dim } Label { text: App.renderTime; font.weight: Font.DemiBold; anchors.right: parent.right } }
                    Item { width: parent.width; height: 18; Label { text: "Disk space"; color: Theme.dim } Label { text: App.diskText; anchors.right: parent.right } }
                    Item { width: parent.width; height: 18; Label { text: Qt.platform.os === "osx" ? "Memory" : "GPU memory"; color: Theme.dim } Label { text: App.memoryText; anchors.right: parent.right } }
                    LimitSlider { width: parent.width; visible: !!App.limitInfo.ok }
                    Item {
                        width: parent.width; height: 32; visible: App.engineLoaded
                        Label { text: "Model loaded"; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
                        Btn {
                            text: "Unload"; implicitHeight: 28; fill: "#38383c"; active: !root.job.busy; anchors.right: parent.right; anchors.verticalCenter: parent.verticalCenter
                            hint: "Unloads the model. It also happens by itself after 5 minutes."; onClicked: App.unload()
                        }
                    }
                }
            }
            Item { width: 1; height: 14 }
            Rectangle { width: parent.width; height: 1; color: Theme.line }
            Item {
                id: adv; width: parent.width; height: 46; activeFocusOnTab: true
                property bool isControl: true
                function toggle() { p.advanced = !p.advanced }
                Accessible.role: Accessible.Button; Accessible.name: "Advanced"; Accessible.onPressAction: toggle()
                Label { text: "Advanced"; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter; color: adv.activeFocus ? Theme.accent : Theme.text }
                Pic { name: p.advanced ? "up" : "down"; anchors.right: parent.right; anchors.rightMargin: 7; anchors.verticalCenter: parent.verticalCenter }
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: adv.toggle() }
                Keys.onReturnPressed: toggle()
                Keys.onSpacePressed: toggle()
            }
            Column {
                width: parent.width; visible: p.advanced
                Repeater { model: App.advancedKeys; SettingRow { key: modelData; width: col.width } }
                Item { width: 1; height: 8 }
            }
            Btn { text: "Reset"; active: App.anyChanged && !Render.locked; onClicked: App.resetSettings() }
        }
    }
    Rectangle {
        visible: f.contentHeight > f.height; width: 4; radius: 2; color: "#4a4a4e"; anchors.right: parent.right; anchors.rightMargin: 3
        y: 2 + f.visibleArea.yPosition * (f.height - 4); height: f.visibleArea.heightRatio * (f.height - 4)
    }
}

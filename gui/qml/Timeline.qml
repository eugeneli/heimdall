import QtQuick

Item {
    id: t; implicitHeight: legend + 17
    property int tall: 58                                                    // the thumbnails; below them the colored bar and what its colors mean
    readonly property int barY: tall + 5; readonly property int legend: barY + 15
    property bool resume: false; property real hoverX: -1
    readonly property real span: Math.max(1, App.total - 1)
    function frameAt(x) { return Math.round(Math.max(0, Math.min(1, x / width)) * span) }

    Item {
        width: parent.width; height: t.tall; clip: true
        Rectangle { anchors.fill: parent; color: "#60000000" }
        Row {
            spacing: 1
            Repeater {
                model: App.thumbCount
                Item {
                    width: (t.width + 1) / App.thumbCount - 1; height: t.tall; clip: true
                    Image { anchors.fill: parent; source: App.thumbList[index]; fillMode: Image.PreserveAspectCrop; asynchronous: true; mipmap: true }
                }
            }
        }
    }
    Rectangle {
        id: bar; y: t.barY; width: parent.width; height: 9; radius: 3; color: Theme.track
        Repeater {
            model: App.marks
            Rectangle {
                height: 9; radius: Math.min(3, width / 2); color: Theme.blue; width: Math.max(4, (modelData.hi - modelData.lo) / App.total * bar.width)
                x: Math.max(0, Math.min(bar.width - width, modelData.lo / App.total * bar.width))
            }
        }
    }
    Repeater {
        model: Fixer.marks
        Rectangle { y: t.barY; height: 9; width: Math.max(5, (modelData.hi - modelData.lo) / App.total * t.width); radius: Math.min(3, width / 2); color: Theme.fixed; x: Math.max(0, Math.min(t.width - width, modelData.lo / App.total * t.width)) }
    }
    Repeater {                                                               // what "Render" leaves out
        model: App.partInfo.on && !root.fixing ? [[0, App.partInfo.lo / t.span], [(App.partInfo.hi - 1) / t.span, 1]] : []      // the edges are where the white line was
        Rectangle {
            y: 0; height: t.tall; color: "#c80b0b0d"; x: modelData[0] * t.width; width: (modelData[1] - modelData[0]) * t.width; visible: width > 0
        }
    }
    Rectangle {                                                              // how long the fix that is being made lasts
        visible: Fixer.info.state !== ""; y: -2; height: t.barY + 13; radius: 3; color: "#30e2b04a"; border.width: 2; border.color: Theme.accent
        width: Math.max(6, (Fixer.info.hi - Fixer.info.lo) / App.total * t.width); x: Math.max(0, Math.min(t.width - width, Fixer.info.lo / App.total * t.width))
    }
    Repeater {
        model: App.spotList
        Rectangle { y: t.barY; height: 9; width: 5; radius: 2; color: Theme.amber; x: Math.max(0, Math.min(t.width - 5, modelData.lo / t.span * t.width - 2)) }
    }
    Row {
        y: t.legend; spacing: 17
        Repeater {
            model: [["Upscaled", Theme.blue], ["Check", Theme.amber], ["Fixed", Theme.fixed]]
            Row {
                spacing: 6
                Rectangle { width: 8; height: 8; radius: 2; color: modelData[1]; anchors.verticalCenter: parent.verticalCenter }
                Label { text: modelData[0]; color: Theme.dim; font.pixelSize: 13 }
            }
        }
    }
    Rectangle { width: 3; radius: 1.5; y: -5; height: t.barY + 19; color: "#ffffff"; x: Math.max(0, Math.min(t.width - 3, Player.frame / t.span * t.width - 1.5)) }
    MouseArea {
        enabled: !Render.live; width: parent.width; y: -4; height: t.barY + 13; hoverEnabled: true; preventStealing: true
        onPressed: e => { t.resume = Player.playing; root.contentItem.forceActiveFocus(); Player.goto(t.frameAt(e.x), true) }
        onPositionChanged: e => { t.hoverX = e.x; if (pressed) Player.goto(t.frameAt(e.x), true) }
        onReleased: e => { Player.goto(t.frameAt(e.x), false); if (t.resume) Player.play() }
        onExited: t.hoverX = -1
    }
    component Grip: Item {                                                   // one end of the part to render: a bracket that can be dragged
        id: g; property int side; property int at: -1                        // the frame it is dragged to
        readonly property int f: at >= 0 ? at : side < 0 ? App.partInfo.lo : App.partInfo.hi - 1
        visible: (App.partInfo.on || at >= 0) && !root.fixing; width: 10; height: t.tall + 8; y: -4; x: f / t.span * t.width - (side < 0 ? 2 : 8)
        Rectangle { width: 4; height: parent.height; radius: 1.5; color: Theme.accent; x: g.side < 0 ? 0 : 6 }
        Rectangle { width: 10; height: 4; radius: 1.5; color: Theme.accent }
        Rectangle { width: 10; height: 4; radius: 1.5; color: Theme.accent; y: parent.height - 4 }
        MouseArea {
            enabled: !Render.locked; anchors.fill: parent; anchors.margins: -5; preventStealing: true; cursorShape: Qt.SizeHorCursor
            function move(e) { const f = t.frameAt(mapToItem(t, e.x, 0).x); g.at = g.side < 0 ? Math.min(f, App.partInfo.hi - 1) : Math.max(f, App.partInfo.lo); Player.goto(g.at, true) }
            onPressed: root.contentItem.forceActiveFocus()
            onPositionChanged: e => move(e)
            onReleased: { if (g.at >= 0) { Player.goto(g.at, false); App.setPart(g.side) } g.at = -1 }
            onCanceled: g.at = -1
        }
    }
    Grip { side: -1 }
    Grip { side: 1 }
    Rectangle {
        visible: t.hoverX >= 0; color: Theme.panel; radius: 6; height: 24; width: ht.implicitWidth + 16; y: -30; x: Math.max(0, Math.min(t.width - width, t.hoverX - width / 2))
        Label { id: ht; anchors.centerIn: parent; font.pixelSize: 13; text: t.hoverX >= 0 ? App.timeAt(t.frameAt(t.hoverX)) : "" }
    }
}

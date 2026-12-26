import QtQuick

Item {
    id: t; implicitHeight: 92
    property bool resume: false; property real hoverX: -1; property real above: 4
    readonly property real span: Math.max(1, App.total - 1)
    function frameAt(x) { return Math.round(Math.max(0, Math.min(1, x / width)) * span) }

    Item {
        width: parent.width; height: 50; clip: true
        Rectangle { anchors.fill: parent; color: "#0b0b0c" }
        Row {
            spacing: 1
            Repeater {
                model: App.thumbCount
                Item {
                    width: (t.width + 1) / App.thumbCount - 1; height: 50; clip: true
                    Image { anchors.fill: parent; source: App.thumbList[index]; fillMode: Image.PreserveAspectCrop; asynchronous: true; mipmap: true }
                }
            }
        }
        Rectangle { anchors.fill: parent; anchors.margins: -4; radius: 9; color: "transparent"; border.width: 4; border.color: Theme.bg }
    }
    Rectangle {
        id: bar; y: 56; width: parent.width; height: 10; radius: 3; color: Theme.box
        Repeater {
            model: App.marks
            Rectangle {
                height: 10; radius: Math.min(3, width / 2); color: Theme.blue; width: Math.max(4, (modelData.hi - modelData.lo) / App.total * bar.width)
                x: Math.max(0, Math.min(bar.width - width, modelData.lo / App.total * bar.width))
            }
        }
    }
    Repeater {
        model: Fixer.marks
        Rectangle { y: 56; height: 10; width: Math.max(5, (modelData.hi - modelData.lo) / App.total * t.width); radius: Math.min(3, width / 2); color: Theme.fixed; x: Math.max(0, Math.min(t.width - width, modelData.lo / App.total * t.width)) }
    }
    Repeater {                                                               // what "Render" leaves out
        readonly property bool mac: Qt.platform.os === "osx"                 // there the edges are where the white line was
        model: !App.partInfo.on || root.fixing ? [] : mac ? [[0, App.partInfo.lo / t.span], [(App.partInfo.hi - 1) / t.span, 1]] : [[0, App.partInfo.lo / App.total], [App.partInfo.hi / App.total, 1]]
        Rectangle {
            y: 0; height: 66; color: "#b8151516"; x: modelData[0] * t.width; width: (modelData[1] - modelData[0]) * t.width; visible: width > 0
            Rectangle { width: 2; height: 66; color: Theme.accent; x: index ? 0 : parent.width - 2 }
        }
    }
    Rectangle {                                                              // how long the fix that is being made lasts
        visible: Fixer.info.state !== ""; y: 0; height: 66; radius: 3; color: "#30e2b04a"; border.width: 1; border.color: Theme.accent
        width: Math.max(6, (Fixer.info.hi - Fixer.info.lo) / App.total * t.width); x: Math.max(0, Math.min(t.width - width, Fixer.info.lo / App.total * t.width))
    }
    Repeater {
        model: App.spotList
        Rectangle { y: 56; height: 10; width: 5; radius: 2; color: Theme.amber; x: Math.max(0, Math.min(t.width - 5, modelData.lo / t.span * t.width - 2)) }
    }
    Row {
        y: 73; spacing: 14
        Repeater {
            model: [["Upscaled", Theme.blue], ["Check", Theme.amber], ["Fixed", Theme.fixed]]
            Row {
                spacing: 6
                Rectangle { width: 8; height: 8; radius: 1; color: modelData[1]; anchors.verticalCenter: parent.verticalCenter }
                Label { text: modelData[0]; color: Theme.dim; font.pixelSize: 12 }
            }
        }
    }
    Rectangle { width: 2; y: -4; height: 74; color: "#ffffff"; x: Math.max(0, Math.min(t.width - 2, Player.frame / t.span * t.width - 1)) }
    Rectangle {
        visible: t.hoverX >= 0; color: "#38383c"; radius: 5; height: 22; width: ht.implicitWidth + 14; y: -28
        readonly property real at: Math.max(0, Math.min(t.width - width, t.hoverX - width / 2)); readonly property bool hit: cmp.visible && at < cmp.x + cmp.width + 4 && at + width > cmp.x - 4
        x: !hit ? at : t.hoverX < cmp.x + cmp.width / 2 && cmp.x > width + 6 || cmp.x + cmp.width + 6 + width > t.width ? cmp.x - width - 6 : cmp.x + cmp.width + 6      // beside Compare, not under it
        Label { id: ht; anchors.centerIn: parent; font.pixelSize: 12; text: t.hoverX >= 0 ? App.timeAt(t.frameAt(t.hoverX)) : "" }
    }
    MouseArea {
        width: parent.width; y: -t.above; height: 70 + t.above; hoverEnabled: true; preventStealing: true      // also the strip above, up to the top of Compare
        onPressed: e => { t.resume = Player.playing; root.contentItem.forceActiveFocus(); Player.goto(t.frameAt(e.x), true) }
        onPositionChanged: e => { t.hoverX = e.x; if (pressed) Player.goto(t.frameAt(e.x), true) }
        onReleased: e => { Player.goto(t.frameAt(e.x), false); if (t.resume) Player.play() }
        onExited: t.hoverX = -1
    }
    Item {                                                                   // Compare, above the area that is being fixed or one on screen whose versions were made
        id: cmp; readonly property bool making: root.fixing; readonly property var r: making ? Fixer.info : Fixer.look_
        visible: making ? Fixer.info.state === "draw" : Fixer.look_.ok && !root.going && !root.job.busy && Fixer.strip.state !== "running" && Fixer.strip.state !== "review"
        readonly property real mid: (r.lo + r.hi) / 2 / App.total * t.width
        width: cb.width; height: 28; y: -38; x: Math.max(0, Math.min(t.width - width, mid - width / 2))
        Rectangle { width: 9; height: 9; rotation: 45; color: cb.color; x: Math.max(6, Math.min(cmp.width - 15, cmp.mid - cmp.x - 4.5)); y: 22 }
        Btn { id: cb; text: "Compare"; primary: true; implicitHeight: 28; active: !cmp.making || Fixer.info.ready; hint: cmp.making ? "" : "See the versions again"; onClicked: cmp.making ? Fixer.make() : Fixer.compareAgain() }
    }
}

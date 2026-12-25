import QtQuick
import Upscaler
import "."

Window {
    id: root
    width: Math.min(1480, Screen.desktopAvailableWidth - 60); height: Math.min(900, Screen.desktopAvailableHeight - 60)
    minimumWidth: 900; minimumHeight: 560
    flags: Qt.Window | Qt.FramelessWindowHint                      // our header is the title bar (gui/frame.py)
    visible: true; color: Theme.bg; title: App.isOpen ? App.fileName + " - Heimdall" : "Heimdall"
    property bool settingsOpen: false
    property int settingsTick: 0                                    // goes up when any setting moved: the rows read theirs again
    property real zoom: 1; property real cx: .5; property real cy: .5
    property Item tipOwner: null; property Item menuOwner: null; property var menuPick: null
    readonly property var job: App.jobInfo
    readonly property var rd: Render.info
    readonly property bool going: rd.state === "waiting" || rd.state === "running" || rd.state === "pausing"
    readonly property bool keysFree: App.isOpen && !menuOwner && !Render.live && !leaving.visible && !saving.visible && Fixer.info.state !== "pick"
    readonly property bool fixing: Fixer.info.state === "draw" || Fixer.info.state === "make"
    property bool quitting: false; property bool deleting: false
    readonly property bool onControl: !!(activeFocusItem && activeFocusItem.isControl)
    onClosing: e => {
        if (root.going && !root.quitting) { e.accepted = false; leaving.visible = true; leaving.forceActiveFocus(); return }
        if (!root.quitting) {
            saving.what = App.workText()
            if (saving.what !== "") { e.accepted = false; Player.pause(); saving.visible = true; saveBtn.forceActiveFocus(); return }
        }
        if (root.deleting) { root.visible = false; App.quitAndDelete() } else App.quit()
    }
    Connections { target: Render; function onCloseNow() { root.quitting = true; root.close() } }
    Connections {
        target: App
        function onSettingsChanged() { root.settingsTick++ }
        function onChanged() { root.look(.5, .5, 1); root.settingsTick++ }
    }

    function look(x, y, z) { const m = .5 / z; zoom = z; cx = Math.max(m, Math.min(1 - m, x)); cy = Math.max(m, Math.min(1 - m, y)) }
    function showTip(item, text, wait) {
        if (tip.visible && tipOwner === item) { tipText.text = text; placeTip(); return }       // the same box with new words: no flicker
        tip.visible = false; tipOwner = item; tipText.text = text; tipDelay.interval = Math.max(1, wait); tipDelay.restart()
    }
    function placeTip() {
        const o = root.tipOwner, wide = o.width > 250, p = o.mapToItem(root.contentItem, 0, 0)
        tip.width = wide ? o.width : Math.min(300, tipText.implicitWidth + 25)
        tip.x = Math.max(8, Math.min(root.width - tip.width - 8, wide ? p.x : p.x + o.width / 2 - tip.width / 2))
        tip.y = p.y - tip.height - 4 < 4 ? p.y + o.height + 4 : p.y - tip.height - 4
    }
    function hideTip(item) { if (tipOwner === item) { tipDelay.stop(); tip.visible = false; tipOwner = null } }
    function menuWidth(o) { let w = 0; for (const x of o) { tm.text = x.text; w = Math.max(w, tm.advanceWidth) } return Math.ceil(w) + 40 }
    function openMenu(owner, options, index, pick) {
        menuPick = pick; menu.options = options; menu.index = index
        const p = owner.mapToItem(root.contentItem, 0, owner.height + 4), h = options.length * 31 + 10
        menu.width = Math.max(owner.width, menuWidth(options)); menu.x = p.x + owner.width - menu.width
        menu.y = p.y + h > root.height - 8 ? Math.max(8, p.y - owner.height - 8 - h) : p.y
        menuOwner = owner; menu.forceActiveFocus()
    }
    function closeMenu() { if (menuOwner) { const o = menuOwner; menuOwner = null; o.forceActiveFocus() } }
    TextMetrics { id: tm; font.family: Theme.font; font.pixelSize: Theme.size }

    Shortcut { sequence: "Space"; enabled: root.keysFree && !root.onControl; onActivated: Player.toggle() }
    Shortcut { sequence: "Left"; enabled: root.keysFree && !root.onControl; onActivated: Player.goto(Player.frame - 1, false) }
    Shortcut { sequence: "Right"; enabled: root.keysFree && !root.onControl; onActivated: Player.goto(Player.frame + 1, false) }
    Shortcut { sequence: "Shift+Left"; enabled: root.keysFree; onActivated: App.jump(-5) }
    Shortcut { sequence: "Shift+Right"; enabled: root.keysFree; onActivated: App.jump(5) }
    Shortcut { sequence: "Home"; enabled: root.keysFree; onActivated: Player.goto(0, false) }
    Shortcut { sequence: "End"; enabled: root.keysFree; onActivated: Player.goto(App.total - 1, false) }
    Shortcut { sequence: "X"; enabled: root.keysFree; onActivated: App.flip(1) }
    Shortcut { sequence: "N"; enabled: root.keysFree; onActivated: App.nextSpot(1) }
    Shortcut { sequence: "Shift+N"; enabled: root.keysFree; onActivated: App.nextSpot(-1) }
    Shortcut { sequence: "M"; enabled: App.isOpen && !root.menuOwner && !leaving.visible && !saving.visible && Fixer.info.state !== "pick"; onActivated: App.markSpot() }
    Shortcut { sequence: "F"; enabled: root.keysFree && !root.fixing; onActivated: Fixer.start() }
    Shortcut { sequence: "["; enabled: root.keysFree && !root.fixing; onActivated: App.setPart(-1) }
    Shortcut { sequence: "]"; enabled: root.keysFree && !root.fixing; onActivated: App.setPart(1) }
    Shortcut { sequence: "Escape"; enabled: root.keysFree && root.fixing; onActivated: Fixer.cancel() }
    Shortcut { sequence: "Ctrl+O"; enabled: Fixer.info.state === "" && !root.menuOwner && !leaving.visible && !saving.visible; onActivated: App.browse(root) }

    DropArea {
        id: drop; anchors.fill: parent; z: 50; enabled: !leaving.visible && !saving.visible
        onDropped: d => { if (d.hasUrls) App.openUrl(d.urls[0]) }
        Rectangle { anchors.fill: parent; visible: drop.containsDrag; color: "#20e2b04a"; border.width: 2; border.color: Theme.accent }
    }

    // ------------------------------------------------------------ nothing open yet
    Image { visible: !App.isOpen; anchors { fill: parent; topMargin: head.height + 1 } source: "../icons/bridge.png"; fillMode: Image.PreserveAspectCrop; smooth: true }   // the Bifrost
    Column {
        visible: !App.isOpen; anchors.centerIn: parent; spacing: 16
        Label { text: "Open a video to start"; font.pixelSize: 20; font.weight: Font.DemiBold; anchors.horizontalCenter: parent.horizontalCenter }
        Label { text: "Or drop one here."; color: Theme.dim; anchors.horizontalCenter: parent.horizontalCenter }
        Btn { text: "Open video"; primary: true; implicitHeight: 38; anchors.horizontalCenter: parent.horizontalCenter; onClicked: App.browse(root) }
        Label {
            visible: text !== ""; text: !App.isOpen && App.noticeList.length ? App.noticeList[0].text : ""; color: Theme.amber
            width: Math.min(560, root.width - 80); wrapMode: Text.Wrap; horizontalAlignment: Text.AlignHCenter; anchors.horizontalCenter: parent.horizontalCenter
        }
    }

    // ------------------------------------------------------------ header
    Item {
        id: head; width: parent.width; height: 56
        readonly property bool picking: Fixer.info.state === "pick"
        readonly property real room: width - 16 - (brand.width + ttl.width + ob.width + 24) - (hr2.width + 12 + caps.width) - 24      // for the file's name and info
        Row {
            anchors.verticalCenter: parent.verticalCenter; x: 16; spacing: 8; enabled: !head.picking
            Image { id: brand; source: "../icons/heimdall.png"; width: 28; height: 28; sourceSize: Qt.size(56, 56); smooth: true; anchors.verticalCenter: parent.verticalCenter }
            Label { id: ttl; text: "Heimdall"; font.pixelSize: 15; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter; rightPadding: 10 }
            Btn { id: ob; visible: App.isOpen; icon: "folder"; quiet: true; hint: "Open another video"; onClicked: App.browse(root) }
            Label { visible: App.isOpen; text: App.fileName; font.pixelSize: 14; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideMiddle
                    width: Math.max(60, Math.min(implicitWidth, head.room - (fi.visible ? fi.implicitWidth + 8 : 0))) }
            Label { id: fi; visible: App.isOpen && head.room >= Math.min(fn.advanceWidth, 260) + implicitWidth + 8; text: App.fileInfo; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
        }
        TextMetrics { id: fn; text: App.fileName; font.pixelSize: 14; font.weight: Font.DemiBold; font.family: Theme.font }
        Row {
            id: hr2; enabled: !head.picking
            anchors.verticalCenter: parent.verticalCenter; anchors.right: caps.left; anchors.rightMargin: 12; spacing: 8
            Btn { visible: App.isOpen; icon: "settings"; hint: "Settings"; on: root.settingsOpen; onClicked: root.settingsOpen = !root.settingsOpen }
            Btn { visible: App.isOpen && !Render.locked; text: App.partInfo.on ? "Render part" : "Render video"; hint: App.partInfo.text; primary: true; active: App.canPreview && !root.job.busy && !root.fixing && Fixer.strip.state !== "running" && Fixer.strip.state !== "review"; onClicked: Render.start() }
        }
        Rectangle { visible: App.isOpen; width: 1; height: 26; color: Theme.line; anchors { verticalCenter: parent.verticalCenter; right: caps.left; rightMargin: 4 } }
        Row {
            id: caps; anchors.right: parent.right
            WinBtn { icon: "win_min"; hint: "Minimize"; onClicked: root.showMinimized() }
            WinBtn { icon: root.visibility === Window.Maximized ? "win_restore" : "win_max"; hint: root.visibility === Window.Maximized ? "Restore" : "Maximize"; onClicked: root.visibility === Window.Maximized ? root.showNormal() : root.showMaximized() }
            WinBtn { icon: "win_close"; hint: "Close"; danger: true; onClicked: root.close() }
        }
    }
    Rectangle {                                                          // a thin line of the Bifrost under the header
        anchors.top: head.bottom; width: parent.width; height: 1; opacity: .75
        gradient: Gradient { orientation: Gradient.Horizontal; GradientStop { position: 0; color: "#e8483c" } GradientStop { position: .2; color: "#f08a2c" } GradientStop { position: .4; color: "#f5c33b" }
                             GradientStop { position: .6; color: "#5fb36a" } GradientStop { position: .8; color: "#3f86c6" } GradientStop { position: 1; color: "#7a55b0" } }
    }
    SettingsPanel { id: panel; visible: App.isOpen && root.settingsOpen; width: 396; anchors { right: parent.right; top: head.bottom; bottom: parent.bottom } }

    // ------------------------------------------------------------ pictures, buttons, timeline
    Item {
        id: main; visible: App.isOpen
        anchors { left: parent.left; leftMargin: 16; right: panel.visible ? panel.left : parent.right; rightMargin: 16; top: head.bottom; topMargin: panel.visible ? 16 : 0; bottom: parent.bottom; bottomMargin: 10 }

        Column {
            id: notes; width: parent.width; spacing: 6
            Repeater {
                model: App.noticeList
                Rectangle {
                    width: notes.width; height: Math.max(36, nt.implicitHeight + 18); radius: 7; color: Theme.box
                    Pic { name: "warn"; tone: "_amber"; px: 17; x: 12; anchors.verticalCenter: parent.verticalCenter }
                    Label { id: nt; x: 38; width: parent.width - 84; text: modelData.text; wrapMode: Text.Wrap; anchors.verticalCenter: parent.verticalCenter }
                    Btn { icon: "close"; quiet: true; hint: "Dismiss"; implicitHeight: 28; anchors { right: parent.right; rightMargin: 4; verticalCenter: parent.verticalCenter } onClicked: App.dismiss(modelData.key) }
                }
            }
        }

        Item {
            id: area; width: parent.width; y: notes.height ? notes.height + 10 : 0; height: (Render.live ? strip.y : transport.y) - y - 12
            readonly property real gap: 4
            readonly property real wSide: Math.min((width - gap) / 2, height * App.aspect)
            readonly property real wStack: Math.min(width, (height - gap) / 2 * App.aspect)
            readonly property bool stacked: wStack > wSide * 1.02            // whichever shows the pictures larger
            readonly property int pw: Math.max(40, Math.floor(stacked ? wStack : wSide)); readonly property int ph: Math.round(pw / App.aspect)
            readonly property int x0: Math.floor((width - (stacked ? pw : 2 * pw + gap)) / 2)
            readonly property int y0: Math.floor((height - (stacked ? 2 * ph + gap : ph)) / 2)

            Pane { paneName: "paneLeft"; tag: "Original"; width: area.pw; height: area.ph; x: area.x0; y: area.y0; FixBox {} }
            Pane {
                id: up; paneName: "paneRight"; tag: Render.live ? "Upscaled (live)" : "Upscaled"; width: area.pw; height: area.ph
                x: area.stacked ? area.x0 : area.x0 + area.pw + area.gap; y: area.stacked ? area.y0 + area.ph + area.gap : area.y0
                readonly property bool none: App.flipInfo.count === 0
                FixBox {}
                Rectangle {                                                  // a fix on this frame
                    visible: Fixer.here.ok && !Render.live && !root.fixing; color: Theme.bg; radius: 6; height: 28; width: hr.implicitWidth + 14; anchors { right: parent.right; rightMargin: 9; top: parent.top; topMargin: 9 }
                    Row {
                        id: hr; anchors.centerIn: parent; spacing: 6
                        Rectangle { width: 8; height: 8; radius: 1; color: Theme.fixed; anchors.verticalCenter: parent.verticalCenter }
                        Label { text: Fixer.here.text; font.pixelSize: 12; anchors.verticalCenter: parent.verticalCenter }
                        Btn { visible: !root.going && Fixer.strip.state !== "running" && Fixer.strip.state !== "review"; text: Fixer.here.undo ? "Keep it" : "Undo"; implicitHeight: 22; hint: Fixer.here.undo ? "" : "Undo fix"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.remove() }
                    }
                }

                Column {
                    visible: up.none && !root.job.busy && !Render.live && !root.fixing; anchors.centerIn: parent; spacing: 6; width: parent.width - 40
                    Label { text: "Not upscaled yet"; color: Theme.dim; font.pixelSize: 15; width: parent.width; horizontalAlignment: Text.AlignHCenter }
                }
                Label {
                    visible: Render.live && !Render.livePicture; anchors.centerIn: parent; color: Theme.dim; font.pixelSize: 15; width: parent.width - 40; horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap
                    text: "Waiting for first frame..."
                }
                Rectangle {                                                  // a preview in the making
                    visible: root.job.busy; anchors.centerIn: parent; width: Math.min(330, parent.width - 24); height: jc.height + 30; radius: 10; color: "#f01d1d1f"
                    Column {
                        id: jc; x: 18; y: 15; width: parent.width - 36; spacing: 9
                        Label { text: root.job.text; font.pixelSize: 14; font.weight: Font.DemiBold; width: parent.width; elide: Text.ElideRight }
                        Rectangle {
                            width: parent.width; height: 6; radius: 3; color: "#3a3a3e"
                            Rectangle { height: 6; radius: 3; color: Theme.accent; width: parent.width * Math.max(.03, root.job.part) }
                        }
                        Item {
                            width: parent.width; height: 28
                            Label { text: root.job.small || (root.job.part >= 0 ? Math.round(root.job.part * 100) + "%" : ""); color: Theme.dim; font.pixelSize: 12; anchors.verticalCenter: parent.verticalCenter }
                            Btn { text: "Cancel"; implicitHeight: 28; anchors.right: parent.right; onClicked: App.cancel() }
                        }
                    }
                }
                Rectangle {                                                  // which preview this is, and the others of this spot
                    visible: !up.none && !root.job.busy && !Render.live && !root.fixing; color: Theme.bg; radius: 6; height: 28; width: fr.implicitWidth + (App.flipInfo.count > 1 ? 8 : 20)
                    x: 9; anchors.bottom: parent.bottom; anchors.bottomMargin: 9
                    Row {
                        id: fr; anchors.centerIn: parent; spacing: 4
                        Btn { visible: App.flipInfo.count > 1; icon: "left"; quiet: true; implicitHeight: 24; implicitWidth: 24; hint: "Switch version (X)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.flip(-1) }
                        Label {
                            text: App.flipInfo.text + (App.flipInfo.count > 1 ? "   " + App.flipInfo.pos + " of " + App.flipInfo.count : "")
                            font.pixelSize: 12; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideRight; width: Math.min(implicitWidth, up.width - 90)
                        }
                        Btn { visible: App.flipInfo.count > 1; icon: "right"; quiet: true; implicitHeight: 24; implicitWidth: 24; hint: "Switch version (X)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.flip(1) }
                    }
                }
            }
        }

        Item {
            id: transport; visible: !Render.live; width: parent.width; height: tight ? 76 : 34; anchors.bottom: line.top; anchors.bottomMargin: line.above + (root.fixing || Fixer.anyLook ? 8 : 4)      // room for Compare above the timeline
            readonly property bool tight: !root.fixing && left.width + 16 + acts.width > width
            Row {
                id: left; spacing: 8; y: 0; height: 34
                Btn { icon: Player.playing ? "pause" : "play"; quiet: true; hint: Player.playing ? "Pause (Space)" : "Play (Space)"; onClicked: Player.toggle() }
                Label { text: App.isOpen ? App.timeAt(Player.frame) : ""; anchors.verticalCenter: parent.verticalCenter; font.pixelSize: 14 }
                Label { text: "/ " + App.durationText; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter; font.pixelSize: 14 }
                Btn { visible: App.hasAudio; icon: Player.muted ? "mute" : "sound"; quiet: true; hint: Player.muted ? "Sound on" : "Mute"; onClicked: Player.mute() }
                Volume { visible: App.hasAudio; anchors.verticalCenter: parent.verticalCenter }
                Btn { visible: root.zoom > 1; text: root.zoom.toFixed(1) + "x"; quiet: true; hint: "Reset zoom (double-click)"; onClicked: root.look(.5, .5, 1) }
            }
            Row {                                                            // the fix tool
                id: tools; visible: root.fixing; spacing: 8; anchors.verticalCenter: parent.verticalCenter; x: acts.x + (acts.width - width) / 2; readonly property bool free: Fixer.info.state === "draw"
                Btn { icon: "whole"; hint: "Whole picture"; active: tools.free; onClicked: Fixer.wholePicture() }
                Btn { id: lb; text: Fixer.info.length; icon: "down"; active: tools.free; hint: "Fix length. Stops at scene changes."; onClicked: root.openMenu(lb, Fixer.lengths, Fixer.info.lengthIndex, i => Fixer.setLength(i)) }
            }
            Row {
                visible: root.fixing; spacing: 8; anchors { right: parent.right; verticalCenter: parent.verticalCenter }
                Btn { text: "Cancel"; active: tools.free; onClicked: Fixer.cancel() }
            }
            Row {
                id: acts; visible: !root.fixing; spacing: 8; y: transport.tight ? 42 : 0
                x: transport.tight ? Math.max(0, main.width - width) : Math.min(main.width - width, Math.max(left.width + 16, (main.width - width) / 2))
                Btn { text: "Preview frame"; active: App.canPreview && !root.job.busy && !root.going; hint: root.going ? "Pause the render first" : ""; onClicked: App.preview(0) }
                Btn { text: "Preview 5 seconds"; active: App.canPreview && !root.job.busy && !root.going; hint: root.going ? "Pause the render first" : ""; onClicked: App.preview(5) }
                Btn { text: "Fix area"; icon: "crop"; active: App.canPreview && !root.job.busy && !root.going && Fixer.strip.state !== "running" && Fixer.strip.state !== "review"; hint: root.going ? "Pause the render first" : "Compare other versions (F)"; onClicked: Fixer.start() }
                Btn { icon: "range_in"; active: !Render.locked; hint: "Render from here ([)"; onClicked: App.setPart(-1) }
                Btn { icon: "range_out"; active: !Render.locked; hint: "Render up to here (])"; onClicked: App.setPart(1) }
                Btn { visible: App.partInfo.on && !Render.locked; icon: "close"; quiet: true; hint: "Clear range"; onClicked: App.setPart(0) }
            }
        }
        Rectangle {                                                          // the spots to check
            visible: !Render.live && !root.fixing && App.spotInfo.count > 0; radius: 7; color: Theme.button; height: wide ? 32 : 24; width: sr.implicitWidth + 4
            readonly property bool wide: main.width - acts.x - acts.width > width + 12 && main.width > 760
            anchors.right: parent.right; y: wide ? transport.y + 1 : line.y + 68
            Row {
                id: sr; anchors.centerIn: parent; spacing: 2
                Btn { icon: "left"; quiet: true; implicitHeight: 24; implicitWidth: 26; hint: "Previous spot (Shift+N)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.nextSpot(-1) }
                Label { text: App.spotInfo.text; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideRight; width: Math.min(implicitWidth, 230) }
                Btn { icon: "right"; quiet: true; implicitHeight: 24; implicitWidth: 26; hint: "Next spot (N)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.nextSpot(1) }
            }
        }
        Timeline { id: line; above: root.fixing || Fixer.anyLook ? 38 : 10; visible: !Render.live; width: parent.width; anchors.bottom: fs.visible ? fs.top : strip.top; anchors.bottomMargin: strip.visible || fs.visible ? 8 : 0 }
        Rectangle {                                                          // what to do with the box
            visible: root.fixing && Fixer.info.text !== ""; color: "#f01d1d1f"; radius: 7; height: 30; width: fx.implicitWidth + 24; x: (parent.width - width) / 2; y: area.y + area.y0 + (area.stacked ? 2 * area.ph + area.gap : area.ph) - 40
            Label { id: fx; anchors.centerIn: parent; text: Fixer.info.text }
        }
        Item {                                                               // fixes for a finished video
            id: fs; visible: fx2.state !== "" && (root.rd.state === "" || root.rd.state === "done") && !root.fixing; width: parent.width; height: 52; anchors.bottom: parent.bottom
            readonly property var fx2: Fixer.strip
            Rectangle { width: parent.width; height: 6; radius: 3; color: Theme.box; Rectangle { height: 6; radius: 3; color: Theme.fixed; width: parent.width * fs.fx2.part } }
            Label { y: 17; height: 32; verticalAlignment: Text.AlignVCenter; text: fs.fx2.text; elide: Text.ElideRight; width: Math.max(0, Math.min(implicitWidth, parent.width - fsr.width - 16)) }
            Row {
                id: fsr; y: 17; spacing: 8; anchors.right: parent.right
                Btn { visible: fs.fx2.state === "ready"; text: "Apply"; primary: true; active: !root.job.busy; hint: "Updates only the changed parts. You can undo after."; onClicked: Fixer.apply() }
                Btn { visible: fs.fx2.state === "running"; text: "Cancel"; onClicked: Fixer.stopApply() }
                Btn { visible: fs.fx2.state === "review"; text: "Undo"; hint: "Back to the earlier video"; onClicked: Fixer.undoApply() }
                Btn { visible: fs.fx2.state === "review"; text: "Keep"; primary: true; hint: "Replaces the earlier video"; onClicked: Fixer.keep() }
            }
        }
        Item {                                                               // the full render
            id: strip; visible: root.rd.state !== "" && !fs.visible; width: parent.width; height: visible ? 52 : 0; anchors.bottom: parent.bottom
            property bool sure: false
            Connections { target: Render; function onChanged() { if (root.rd.state !== "paused") strip.sure = false } }
            Rectangle {
                width: parent.width; height: 6; radius: 3; color: Theme.box
                Item {                                                       // the Bifrost: the bar uncovers its colors
                    height: 6; clip: true; width: parent.width * (root.rd.state === "done" ? 1 : root.rd.part)
                    Rectangle {
                        width: strip.width; height: 6; radius: 3
                        gradient: Gradient { orientation: Gradient.Horizontal; GradientStop { position: 0; color: "#e8483c" } GradientStop { position: .2; color: "#f08a2c" } GradientStop { position: .4; color: "#f5c33b" }
                                             GradientStop { position: .6; color: "#5fb36a" } GradientStop { position: .8; color: "#3f86c6" } GradientStop { position: 1; color: "#7a55b0" } }
                    }
                }
            }
            Row {                                                            // what the buttons on the right leave: the speed goes first, then the text shortens
                y: 17; height: 32; spacing: 14
                readonly property real room: strip.width - sbr.width - 24 - (pc.visible ? pc.width + 14 : 0) - (lf.visible ? lf.width + 14 : 0)
                Label { id: pc; visible: root.rd.state !== "done"; text: root.rd.percent + "%"; font.pixelSize: 18; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter }
                Label { visible: text !== "" && width > 40; text: root.rd.text; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideMiddle
                        width: Math.max(0, Math.min(implicitWidth, parent.room - (sp.visible ? sp.implicitWidth + 14 : 0) - 14)) }
                Label { id: lf; visible: text !== ""; text: root.rd.left; anchors.verticalCenter: parent.verticalCenter }
                Label { id: sp; visible: text !== "" && parent.room > implicitWidth + 200; text: root.rd.speed; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
            }
            Row {
                id: sbr; y: 17; spacing: 8; anchors.right: parent.right
                Btn { visible: root.going; icon: Render.awake ? "eye" : "eye_off"; primary: Render.awake; hint: Render.awake ? "Keeps the PC awake until the render is done" : "The PC may sleep, which pauses the render"; onClicked: Render.setAwake(!Render.awake) }
                Btn { visible: root.going; icon: "live"; primary: root.rd.liveOn; hint: root.rd.liveOn ? "Live preview: on" : "Live preview: off"; onClicked: Render.setLive(!root.rd.liveOn) }
                Btn { visible: root.rd.state === "running"; icon: App.marked ? "check" : "flag"; hint: App.marked ? "Marked to check later" : "Mark for fixing (M)"; onClicked: App.markSpot() }
                Btn { visible: root.going; text: "Pause"; icon: "pause"; active: root.rd.state !== "pausing"; hint: "Frees the GPU. You can go on later, even after a restart."; onClicked: Render.pause() }
                Btn { visible: root.rd.state === "paused" && !strip.sure; text: "Cancel render"; active: !root.job.busy; onClicked: strip.sure = true }
                Label { visible: root.rd.state === "paused" && strip.sure; text: "Delete finished part?"; height: 32; verticalAlignment: Text.AlignVCenter }
                Btn { visible: root.rd.state === "paused" && strip.sure; text: "Delete"; onClicked: Render.discard() }
                Btn { visible: root.rd.state === "paused" && strip.sure; text: "Keep"; onClicked: strip.sure = false }
                Btn { visible: root.rd.state === "paused" && !strip.sure; text: "Resume"; icon: ""; primary: true; active: !root.job.busy; onClicked: Render.resume() }
                Btn { visible: root.rd.state === "done"; text: "Show in folder"; icon: "folder"; onClicked: Render.showFile() }
                Btn { visible: root.rd.state === "done"; icon: "close"; quiet: true; hint: "Dismiss"; onClicked: Render.seen() }
            }
        }
    }

    Label {
        visible: App.buildText !== ""; text: App.buildText; color: Theme.dim; font.pixelSize: 12
        x: App.isOpen ? main.x + main.width - width : (root.width - width) / 2; y: root.height - (App.isOpen ? 30 + (strip.visible || fs.visible ? 60 : 0) : 40)
    }

    Picker { z: 40; anchors { fill: parent; topMargin: head.height + 1 } visible: Fixer.info.state === "pick"; property bool isControl: true }

    // ------------------------------------------------------------ closing while a render runs
    Rectangle {
        id: leaving; z: 65; visible: false; anchors.fill: parent; color: "#b0000000"; property bool isControl: true      // (not a place to drag the window: gui/frame.py)
        Keys.onEscapePressed: visible = false
        MouseArea { anchors.fill: parent; hoverEnabled: true }
        Rectangle {
            anchors.centerIn: parent; width: 440; height: lc.height + 44; radius: 10; color: Theme.panel; border.width: 1; border.color: Theme.edge
            Column {
                id: lc; x: 22; y: 22; width: parent.width - 44; spacing: 14
                Label { text: "A render is running"; font.pixelSize: 16; font.weight: Font.DemiBold }
                Label { text: root.rd.state === "pausing" ? "Pausing..." : "It can go on without this window. Open the app again to see how far it is."; color: Theme.dim; width: parent.width; wrapMode: Text.Wrap }
                Row {
                    spacing: 8; anchors.right: parent.right
                    Btn { text: "Cancel"; quiet: true; active: root.rd.state !== "pausing"; onClicked: leaving.visible = false }
                    Btn { text: "Pause and close"; active: root.rd.state !== "pausing"; onClicked: Render.closing("pause") }
                    Btn { visible: root.rd.state === "running"; text: "Keep rendering"; primary: true; onClicked: Render.closing("keep") }
                }
            }
        }
    }

    // ------------------------------------------------------------ closing with work on a video
    Rectangle {
        id: saving; z: 65; visible: false; anchors.fill: parent; color: "#b0000000"; property string what; property bool isControl: true
        Keys.onEscapePressed: visible = false
        MouseArea { anchors.fill: parent; hoverEnabled: true; onWheel: e => e.accepted = true }
        Rectangle {
            anchors.centerIn: parent; width: 440; height: vc.height + 44; radius: 10; color: Theme.panel; border.width: 1; border.color: Theme.edge
            Column {
                id: vc; x: 22; y: 22; width: parent.width - 44; spacing: 14
                Label { text: "Save your work?"; font.pixelSize: 16; font.weight: Font.DemiBold }
                Label { text: saving.what + (Fixer.strip.state === "ready" ? " " + Fixer.strip.text + "." : "") + "\nYour original and finished videos are kept either way."; color: Theme.dim; width: parent.width; wrapMode: Text.Wrap }
                Row {
                    spacing: 8; anchors.right: parent.right
                    Btn { text: "Cancel"; quiet: true; onClicked: saving.visible = false }
                    Btn { text: "Delete work"; onClicked: { root.quitting = root.deleting = true; root.close() } }
                    Btn { id: saveBtn; text: "Save"; primary: true; onClicked: { root.quitting = true; root.close() } }
                }
            }
        }
    }

    // ------------------------------------------------------------ dropdown list
    MouseArea { anchors.fill: parent; z: 60; visible: root.menuOwner !== null; onPressed: root.closeMenu(); onWheel: root.closeMenu(); property bool isControl: true }
    Rectangle {
        id: menu; z: 61; visible: root.menuOwner !== null; color: "#2f2f33"; border.width: 1; border.color: "#55555a"; radius: 8; height: mc.height + 10
        property var options: []; property int index: 0
        function move(d) { let i = index + d; while (i >= 0 && i < options.length && !options[i].ok) i += d; if (i >= 0 && i < options.length) index = i }
        function pick(i) { if (options[i] && options[i].ok) { const f = root.menuPick; root.closeMenu(); f(i) } }
        Keys.onPressed: e => {
            e.accepted = true
            if (e.key === Qt.Key_Down) move(1)
            else if (e.key === Qt.Key_Up) move(-1)
            else if (e.key === Qt.Key_Return || e.key === Qt.Key_Enter || e.key === Qt.Key_Space) pick(index)
            else if (e.key === Qt.Key_Escape || e.key === Qt.Key_Tab) root.closeMenu()
            else e.accepted = false
        }
        Column {
            id: mc; x: 5; y: 5; width: parent.width - 10
            Repeater {
                model: menu.options
                Rectangle {
                    width: mc.width; height: 31; radius: 5; color: modelData.ok && menu.index === index ? "#42424a" : "transparent"
                    Label { x: 10; anchors.verticalCenter: parent.verticalCenter; text: modelData.text; color: modelData.ok ? Theme.text : "#8d8d93" }
                    MouseArea { anchors.fill: parent; hoverEnabled: true; cursorShape: modelData.ok ? Qt.PointingHandCursor : Qt.ArrowCursor; onEntered: if (modelData.ok) menu.index = index; onClicked: menu.pick(index) }
                }
            }
        }
    }

    // ------------------------------------------------------------ explanations
    Timer {
        id: tipDelay
        onTriggered: {
            if (!root.tipOwner) return
            root.placeTip(); tip.visible = true
        }
    }
    Rectangle {
        id: tip; z: 70; visible: false; color: "#38383c"; border.width: 1; border.color: "#55555a"; radius: 8; height: tipText.height + 18
        Label { id: tipText; x: 12; y: 9; width: tip.width - 24; wrapMode: Text.Wrap; lineHeight: 1.1 }
    }
}

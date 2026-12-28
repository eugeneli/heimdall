import QtQuick
import Upscaler

Window {
    id: root
    width: Math.min(1480, Screen.desktopAvailableWidth - 60); height: Math.min(900, Screen.desktopAvailableHeight - 60)
    minimumWidth: 900; minimumHeight: 600
    flags: Qt.platform.os === "osx" ? Qt.Window : Qt.Window | Qt.FramelessWindowHint      // our header is the title bar (gui/frame.py); a Mac window has its own above it
    visible: true; color: Theme.bg; title: App.isOpen ? App.fileName + " - Heimdall" : "Heimdall"
    property bool more: false                                       // the advanced settings are shown
    property int settingsTick: 0                                    // goes up when any setting moved: the values read theirs again
    property real zoom: 1; property real cx: .5; property real cy: .5
    property Item tipOwner: null; property Item menuOwner: null; property var menuPick: null
    readonly property var job: App.jobInfo
    readonly property var rd: Render.info
    readonly property bool going: rd.state === "waiting" || rd.state === "running" || rd.state === "pausing"
    readonly property bool asking: leaving.visible || saving.visible      // (a video from the Dock has to wait then too: upscaler_gui.py)
    readonly property bool keysFree: App.isOpen && !menuOwner && !Render.live && !leaving.visible && !saving.visible && !picking
    readonly property bool picking: Fixer.info.state === "pick"
    readonly property bool fixing: Fixer.info.state === "draw" || Fixer.info.state === "make"
    property bool quitting: false; property bool deleting: false
    readonly property bool onControl: !!(activeFocusItem && activeFocusItem.isControl)
    onWidthChanged: closeMenu(); onHeightChanged: closeMenu()               // (it would stay where its button was)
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
        function onChanged() { root.closeMenu(); root.look(.5, .5, 1); root.settingsTick++ }
        function onKeysChanged() { root.closeMenu() }
    }

    function look(x, y, z) { const m = .5 / z; zoom = z; cx = Math.max(m, Math.min(1 - m, x)); cy = Math.max(m, Math.min(1 - m, y)) }
    function showTip(item, text, wait) {
        if (tip.visible && tipOwner === item) { tipText.text = text; placeTip(); return }       // the same box with new words: no flicker
        tip.visible = false; tipOwner = item; tipText.text = text; tipDelay.interval = Math.max(1, wait); tipDelay.restart()
    }
    function placeTip() {
        const o = root.tipOwner, p = o.mapToItem(root.contentItem, 0, 0)
        tip.width = Math.min(300, tipText.implicitWidth + 25)
        tip.x = Math.max(8, Math.min(root.width - tip.width - 8, p.x + o.width / 2 - tip.width / 2))
        tip.y = p.y - tip.height - 4 < 4 ? p.y + o.height + 4 : p.y - tip.height - 4
    }
    function hideTip(item) { if (tipOwner === item) { tipDelay.stop(); tip.visible = false; tipOwner = null } }
    function menuWidth(o) { let w = 0; for (const x of o) { tm.text = x.text; w = Math.max(w, tm.advanceWidth) } return Math.ceil(w) + 40 }
    function openMenu(owner, options, index, pick, help) {                    // (no options: the memory limit)
        const p = owner.mapToItem(root.contentItem, 0, 0)
        menuPick = pick; menu.options = options || []; menu.index = menu.now = index; menu.help = help || ""; menu.limit = !options
        menu.width = Math.max(owner.width, menuWidth(menu.options), help ? 300 : 0); menu.x = Math.max(8, Math.min(p.x, root.width - menu.width - 8))
        menu.above = p.y; menu.below = p.y + owner.height; menuOwner = owner
        if (menu.limit) slider.forceActiveFocus(); else menu.forceActiveFocus()
    }
    function noFocus() { const o = activeFocusItem; if (o && o !== contentItem) o.focus = false }      // the keys belong to the player again (contentItem.forceActiveFocus() would give them back to o)
    function gone(o) { if (!o.visible) o.focus = false }                      // a control that isn't there any more would still hear the keys
    function closeMenu(mouse) { if (menuOwner) { const o = menuOwner; menuOwner = null; if (mouse || !o.visible) noFocus(); else o.forceActiveFocus() } }      // (after a click, Space plays again)
    TextMetrics { id: tm; font.family: Theme.font; font.pixelSize: 15 }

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
    Shortcut { sequence: "M"; enabled: App.isOpen && !root.menuOwner && !leaving.visible && !saving.visible && !root.picking; onActivated: App.markSpot() }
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

    Backdrop { objectName: "backdrop"; anchors.fill: parent; visible: App.isOpen }

    // ------------------------------------------------------------ nothing open yet
    Item {
        id: start; visible: !App.isOpen; anchors.centerIn: parent; width: 1480 * k; height: 900 * k
        readonly property real k: Math.max(root.width / 1480, root.height / 900)
        Image { anchors.fill: parent; source: "../icons/bridge.jpg"; smooth: true; mipmap: true }
        Image { source: "../icons/h.png"; width: 300 * start.k; height: width; x: (parent.width - width) / 2; y: 133 * start.k; smooth: true; mipmap: true }
        Column {
            y: 496 * start.k; anchors.horizontalCenter: parent.horizontalCenter; spacing: 22
            Label { text: "Drop a video here"; font.pixelSize: 32; font.weight: Font.Light; anchors.horizontalCenter: parent.horizontalCenter }
            Btn { text: "Open video"; primary: true; anchors.horizontalCenter: parent.horizontalCenter; onClicked: App.browse(root) }
            Label {
                visible: text !== ""; text: !App.isOpen && App.noticeList.length ? App.noticeList[0].text : ""; color: Theme.amber
                width: Math.min(560, root.width - 80); wrapMode: Text.Wrap; horizontalAlignment: Text.AlignHCenter; anchors.horizontalCenter: parent.horizontalCenter
            }
        }
    }

    // ------------------------------------------------------------ header
    Item {
        id: head; width: parent.width; height: 48
        readonly property real room: width - 20 - (brand.width + ttl.width + ob.width + 24) - ((busy.visible ? busy.implicitWidth : 0) + 12 + caps.width) - 24      // for the file's name and info
        Row {
            anchors.verticalCenter: parent.verticalCenter; x: 20; spacing: 8; enabled: !root.picking
            Image { id: brand; source: "../icons/heimdall.png"; width: 26; height: 26; sourceSize: Qt.size(52, 52); smooth: true; anchors.verticalCenter: parent.verticalCenter }
            Label { id: ttl; text: "Heimdall"; font.pixelSize: 16; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter; rightPadding: 10 }
            Btn { id: ob; visible: App.isOpen; icon: "folder"; quiet: true; hint: "Open another video"; onClicked: App.browse(root) }
            Label { visible: App.isOpen; text: App.fileName; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideMiddle
                    width: Math.max(60, Math.min(Math.ceil(fn.advanceWidth) + 2, head.room - (fi.visible ? fi.implicitWidth + 8 : 0))) }
            Label { id: fi; visible: App.isOpen && head.room >= Math.min(fn.advanceWidth, 260) + implicitWidth + 8; text: App.fileInfo; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
        }
        TextMetrics { id: fn; text: App.fileName; font.pixelSize: 15; font.family: Theme.font }
        Label { id: busy; visible: App.isOpen && text !== ""; text: App.buildText; color: Theme.dim; font.pixelSize: 13; anchors { verticalCenter: parent.verticalCenter; right: caps.left; rightMargin: 12 } }
        Row {
            id: caps; anchors.right: parent.right; visible: Qt.platform.os !== "osx"; width: visible ? implicitWidth : 0      // (macOS draws its own)
            WinBtn { icon: "win_min"; hint: "Minimize"; onClicked: root.showMinimized() }
            WinBtn { icon: root.visibility === Window.Maximized ? "win_restore" : "win_max"; hint: root.visibility === Window.Maximized ? "Restore" : "Maximize"; onClicked: root.visibility === Window.Maximized ? root.showNormal() : root.showMaximized() }
            WinBtn { icon: "win_close"; hint: "Close"; danger: true; onClicked: root.close() }
        }
    }
    // ------------------------------------------------------------ pictures, buttons, timeline
    Item {
        id: main; visible: App.isOpen && !root.picking; readonly property int pad: 20
        anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: parent.bottom; bottomMargin: 12 }

        Column {
            id: notes; x: main.pad; width: parent.width - 2 * x; spacing: 6
            Repeater {
                model: App.noticeList
                Rectangle {
                    width: notes.width; height: Math.max(36, nt.implicitHeight + 18); radius: 9; color: Theme.button
                    Pic { name: "warn"; tone: "_amber"; px: 17; x: 12; anchors.verticalCenter: parent.verticalCenter }
                    Label { id: nt; x: 38; width: parent.width - 84; text: modelData.text; wrapMode: Text.Wrap; anchors.verticalCenter: parent.verticalCenter }
                    Btn { icon: "close"; quiet: true; hint: "Dismiss"; implicitHeight: 28; anchors { right: parent.right; rightMargin: 4; verticalCenter: parent.verticalCenter } onClicked: App.dismiss(modelData.key) }
                }
            }
        }

        Item {
            id: area; width: parent.width; y: notes.height ? notes.height + 10 : 0; height: transport.y - y - (short_ ? 2 : 8)
            readonly property real gap: 2; readonly property bool short_: root.height < 700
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
                    visible: Fixer.here.ok && !Render.live && !root.fixing; color: Theme.shade; radius: 15; height: 30; width: hr.implicitWidth + 22; anchors { right: parent.right; rightMargin: 10; top: parent.top; topMargin: 8 }
                    Row {
                        id: hr; anchors.centerIn: parent; spacing: 6
                        Rectangle { width: 8; height: 8; radius: 2; color: Theme.fixed; anchors.verticalCenter: parent.verticalCenter }
                        Label { text: App.flipInfo.text === Fixer.here.text ? "Fixed" : Fixer.here.text; font.pixelSize: 13; anchors.verticalCenter: parent.verticalCenter }
                        Btn { visible: !root.going && Fixer.strip.state !== "running" && Fixer.strip.state !== "review"; text: Fixer.here.undo ? "Keep it" : "Undo"; quiet: true; ink: Theme.accentHover; implicitHeight: 24; hint: Fixer.here.undo ? "" : "Undo fix"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.remove() }
                    }
                }

                Column {
                    visible: up.none && !root.job.busy && !Render.live && !root.fixing; anchors.centerIn: parent; spacing: 6; width: parent.width - 40
                    Label { text: "Not upscaled yet"; color: Theme.dim; font.pixelSize: 16; width: parent.width; horizontalAlignment: Text.AlignHCenter }
                }
                Label {
                    visible: Render.live && !Render.livePicture; anchors.centerIn: parent; color: Theme.dim; font.pixelSize: 16; width: parent.width - 40; horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap
                    text: "Waiting for first frame..."
                }
                Rectangle {                                                  // a preview in the making
                    visible: root.job.busy; anchors.centerIn: parent; width: Math.min(330, parent.width - 24); height: jc.height + 30; radius: 14; color: Theme.panel
                    Column {
                        id: jc; x: 18; y: 15; width: parent.width - 36; spacing: 9
                        Label { text: root.job.text; font.pixelSize: 15; font.weight: Font.DemiBold; width: parent.width; elide: Text.ElideRight }
                        Rectangle {
                            width: parent.width; height: 6; radius: 3; color: Theme.track
                            Rectangle { height: 6; radius: 3; color: Theme.accent; width: parent.width * Math.max(.03, root.job.part) }
                        }
                        Item {
                            width: parent.width; height: 28
                            Label { text: root.job.small || (root.job.part >= 0 ? Math.round(root.job.part * 100) + "%" : ""); color: Theme.dim; anchors.verticalCenter: parent.verticalCenter }
                            Btn { text: "Cancel"; implicitHeight: 28; anchors.right: parent.right; onClicked: App.cancel() }
                        }
                    }
                }
                Rectangle {                                                  // which preview this is, and the others of this spot
                    visible: !up.none && !root.job.busy && !Render.live && !root.fixing; color: Theme.shade; radius: 15; height: 30; width: fr.implicitWidth + (App.flipInfo.count > 1 ? 10 : 26) - (rm.visible && App.flipInfo.count < 2 ? 6 : 0)
                    x: 10; anchors.bottom: parent.bottom; anchors.bottomMargin: 10
                    Row {
                        id: fr; anchors.centerIn: parent; spacing: 4
                        Btn { visible: App.flipInfo.count > 1; icon: "left"; quiet: true; implicitHeight: 24; implicitWidth: 24; hint: "Switch version (X)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.flip(-1) }
                        Label {
                            text: App.flipInfo.text + (App.flipInfo.count > 1 ? "   " + App.flipInfo.pos + " of " + App.flipInfo.count : "")
                            font.pixelSize: 13; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideRight; width: Math.max(0, Math.min(implicitWidth, up.width - 118))
                        }
                        Btn { visible: App.flipInfo.count > 1; icon: "right"; quiet: true; implicitHeight: 24; implicitWidth: 24; hint: "Switch version (X)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.flip(1) }
                        Btn { id: rm; visible: App.flipInfo.own && !root.going; icon: "close"; quiet: true; implicitHeight: 24; implicitWidth: 24; hint: "Remove preview"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.removePreview() }
                    }
                }
            }
        }

        Item {
            id: transport; x: main.pad; width: parent.width - 2 * x; height: 48; anchors.bottom: line.top
            Row {
                id: left; spacing: 8; x: -8; height: parent.height
                readonly property bool room: { let n = sound.width + acts.width + 8; for (const c of children) if (c !== sound && c.visible) n += c.width + spacing; return root.fixing || n < transport.width }      // (not from the row's own width: that changes with the slider)
                Btn { visible: !Render.live; icon: Player.playing ? "pause" : "play"; quiet: true; hint: Player.playing ? "Pause (Space)" : "Play (Space)"; anchors.verticalCenter: parent.verticalCenter; onClicked: Player.toggle() }
                Label { text: App.isOpen ? App.timeAt(Player.frame) : ""; anchors.verticalCenter: parent.verticalCenter; font.pixelSize: 28; font.weight: Font.Light; font.features: { "tnum": 1 } leftPadding: Render.live ? 8 : 0 }
                Label { text: App.durationText; color: Theme.dim; anchors.verticalCenter: parent.verticalCenter; topPadding: 8; rightPadding: 12; font.pixelSize: 15 }
                Btn { visible: App.hasAudio && !Render.live; icon: Player.muted ? "mute" : "sound"; quiet: true; hint: Player.muted ? "Sound on" : "Mute"; anchors.verticalCenter: parent.verticalCenter; onClicked: Player.mute() }
                Volume { id: sound; visible: App.hasAudio && !Render.live && left.room; anchors.verticalCenter: parent.verticalCenter }
                Btn { visible: root.zoom > 1; text: root.zoom.toFixed(1) + "x"; quiet: true; hint: "Reset zoom (double-click)"; anchors.verticalCenter: parent.verticalCenter; onClicked: root.look(.5, .5, 1) }
            }
            Label { visible: root.fixing; text: Fixer.info.text; color: Theme.dim; font.pixelSize: 16; anchors { right: parent.right; verticalCenter: parent.verticalCenter } }      // what to do with the box
            Row {
                id: acts; visible: !root.fixing && !Render.live; spacing: 4; height: parent.height; anchors.right: parent.right; anchors.rightMargin: -8
                readonly property string wait: root.going ? "Pause the render first" : ""; readonly property bool can: App.canPreview && !root.job.busy && !root.going; readonly property bool settled: Fixer.strip.state !== "running" && Fixer.strip.state !== "review"
                Btn { visible: Fixer.look_.ok && !root.going && !root.job.busy && acts.settled; text: "Compare"; ink: Theme.accentHover; quiet: true; hint: "See the versions of this fix again"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.compareAgain() }
                Btn { text: "Preview frame"; quiet: true; active: acts.can; hint: acts.wait; anchors.verticalCenter: parent.verticalCenter; onClicked: App.preview(0) }
                Btn { text: "Preview 5 seconds"; quiet: true; active: acts.can; hint: acts.wait; anchors.verticalCenter: parent.verticalCenter; onClicked: App.preview(5) }
                Btn { text: "Fix area"; quiet: true; active: acts.can && acts.settled; hint: acts.wait || "Compare other versions (F)"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.start() }
                Item { width: 6; height: 1 }
                Btn { icon: "range_in"; quiet: true; active: !Render.locked; hint: "Render from here ([)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.setPart(-1) }
                Btn { icon: "range_out"; quiet: true; active: !Render.locked; hint: "Render up to here (])"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.setPart(1) }
                Btn { visible: App.partInfo.on && !Render.locked; icon: "close"; quiet: true; hint: "Clear range"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.setPart(0) }
            }
        }
        Timeline { id: line; x: main.pad; width: parent.width - 2 * x; tall: root.height < 700 ? 40 : 58; anchors.bottom: fs.visible ? fs.top : strip.top; anchors.bottomMargin: strip.visible || fs.visible ? 12 : 8 }
        Row {                                                                // the spots to check
            visible: !Render.live && !root.fixing && App.spotInfo.count > 0; spacing: 2; y: line.y + line.legend - 5; anchors.right: line.right; anchors.rightMargin: -6
            Btn { icon: "left"; quiet: true; implicitHeight: 26; implicitWidth: 26; hint: "Previous spot (Shift+N)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.nextSpot(-1) }
            Label { text: App.spotInfo.text; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideRight; width: Math.min(implicitWidth, 300) }
            Btn { icon: "right"; quiet: true; implicitHeight: 26; implicitWidth: 26; hint: "Next spot (N)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.nextSpot(1) }
        }
        Item {                                                               // fixes for a finished video
            id: fs; visible: fx2.state !== "" && (root.rd.state === "" || root.rd.state === "done") && !root.fixing; x: main.pad; width: parent.width - 2 * x; height: 62; anchors.bottom: sets.top
            readonly property var fx2: Fixer.strip
            Rectangle { width: parent.width; height: 6; radius: 3; color: Theme.track; Rectangle { height: 6; radius: 3; color: Theme.fixed; width: parent.width * fs.fx2.part } }
            Label { y: 12; height: 42; verticalAlignment: Text.AlignVCenter; text: fs.fx2.text; font.pixelSize: 15; elide: Text.ElideRight; width: Math.max(0, Math.min(implicitWidth, parent.width - fsr.width - 16)) }
            Row {
                id: fsr; y: 12; height: 42; spacing: 8; anchors.right: parent.right
                Btn { visible: fs.fx2.state === "ready"; text: "Apply"; primary: true; implicitHeight: 36; active: !root.job.busy; hint: "Updates only the changed parts. Can be undone after."; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.apply() }
                Btn { visible: fs.fx2.state === "running"; text: "Cancel"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.stopApply() }
                Btn { visible: fs.fx2.state === "review"; text: "Undo"; hint: "Back to the earlier video"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.undoApply() }
                Btn { visible: fs.fx2.state === "review"; text: "Keep"; primary: true; implicitHeight: 36; hint: "Replaces the earlier video"; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.keep() }
            }
        }
        Item {                                                               // the full render
            id: strip; visible: root.rd.state !== "" && !fs.visible && !root.fixing && !(root.more && root.height < 700 && root.rd.state === "done"); x: main.pad; width: parent.width - 2 * x; height: visible ? 62 : 0; anchors.bottom: sets.top
            property bool sure: false
            Connections { target: Render; function onChanged() { if (root.rd.state !== "paused") strip.sure = false } }
            Rectangle {
                width: parent.width; height: 6; radius: 3; color: Theme.track
                Item {                                                       // the Bifrost: the bar uncovers its colors
                    height: 6; clip: true; width: parent.width * (root.rd.state === "done" ? 1 : root.rd.part)
                    Rectangle { width: strip.width; height: 6; radius: 3; gradient: Rainbow {} }
                }
            }
            Row {                                                            // what the buttons on the right leave: the speed goes first, then the text shortens
                y: 12; height: 42; spacing: 14
                readonly property real room: strip.width - sbr.width - 24 - (pc.visible ? pc.width + 14 : 0) - (lf.visible ? lf.width + 14 : 0)
                Label { id: pc; visible: root.rd.state !== "done"; text: root.rd.percent + "%"; font.pixelSize: 26; font.features: { "tnum": 1 } anchors.verticalCenter: parent.verticalCenter }
                Label { visible: text !== "" && width > 40; text: root.rd.text; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideMiddle
                        width: Math.max(0, Math.min(implicitWidth, parent.room - (sp.visible ? sp.implicitWidth + 14 : 0) - 14)) }
                Label { id: lf; visible: text !== ""; text: root.rd.left; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter }
                Label { id: sp; visible: text !== "" && parent.room > implicitWidth + 200; text: root.rd.speed; color: Theme.dim; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter }
            }
            Row {
                id: sbr; y: 12; height: 42; spacing: 8; anchors.right: parent.right
                Btn { visible: root.going; icon: Render.awake ? "eye" : "eye_off"; on: Render.awake; readonly property string machine: Qt.platform.os === "osx" ? "Mac" : "PC"; hint: Render.awake ? "Keeps the " + machine + " awake until the render is done" : "The " + machine + " may sleep, which pauses the render"; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.setAwake(!Render.awake) }
                Btn { visible: root.going; icon: "live"; on: root.rd.liveOn; hint: root.rd.liveOn ? "Live preview: on" : "Live preview: off"; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.setLive(!root.rd.liveOn) }
                Btn { visible: root.rd.state === "running"; icon: App.marked ? "check" : "flag"; hint: App.marked ? "Marked to check later" : "Mark to check later (M)"; anchors.verticalCenter: parent.verticalCenter; onClicked: App.markSpot() }
                Btn { visible: root.going; text: "Pause"; primary: true; active: root.rd.state !== "pausing"; hint: "Frees the GPU. The render can be resumed later, even after a restart."; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.pause() }
                LimitValue { visible: root.rd.state === "paused" && !strip.sure && ok; anchors.verticalCenter: parent.verticalCenter }      // (a render that ran out of memory asks for it)
                Btn { visible: root.rd.state === "paused" && !strip.sure; text: "Cancel render"; active: !root.job.busy; anchors.verticalCenter: parent.verticalCenter; onClicked: strip.sure = true }
                Label { visible: root.rd.state === "paused" && strip.sure; text: "Delete finished part?"; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter }
                Btn { visible: root.rd.state === "paused" && strip.sure; text: "Delete"; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.discard() }
                Btn { visible: root.rd.state === "paused" && strip.sure; text: "Keep"; anchors.verticalCenter: parent.verticalCenter; onClicked: strip.sure = false }
                Btn { visible: root.rd.state === "paused" && !strip.sure; text: "Resume"; primary: true; active: !root.job.busy; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.resume() }
                Btn { visible: root.rd.state === "done"; text: "Show in folder"; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.showFile() }
                Btn { visible: root.rd.state === "done"; icon: "close"; quiet: true; hint: "Dismiss"; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.seen() }
            }
        }
        Item {                                                               // the settings, and the main button at their right
            id: sets; visible: !Render.locked || root.fixing; x: main.pad; width: parent.width - 2 * x; height: visible ? Math.max(right.height, root.fixing ? 0 : vf.height) : 0; anchors.bottom: parent.bottom
            readonly property real room: main.height - area.y - (area.short_ ? 150 : 220) - transport.height - line.height - 12 - (fs.visible || strip.visible ? 62 : 0)      // the pictures keep a useful height
            Flickable {                                                      // in a small window the settings scroll
                id: vf; x: -12; y: 2; width: parent.width + 12 - (tight ? right.width + 12 : 0); height: Math.min(vals.height, Math.max(56, sets.room)); visible: !root.fixing
                readonly property bool tight: vals.height > sets.room; contentHeight: vals.height; clip: tight; interactive: tight; boundsBehavior: Flickable.StopAtBounds
                function show(o) { const y = o.mapToItem(vals, 0, 0).y; contentY = Math.max(0, Math.min(contentHeight - height, y < contentY ? y : y + o.height > contentY + height ? y + o.height - height : contentY)) }
                Connections { target: root; function onActiveFocusItemChanged() { let o = root.activeFocusItem; for (let p = o; p; p = p.parent) if (p === vals) { vf.show(o); return } } }      // (Tab reaches the ones out of sight)
            Column {
                id: vals; width: sets.width + 12; spacing: 6
                Flow {
                    width: sets.width - right.width; spacing: 8
                    Repeater { model: App.basicKeys; SettingValue { key: modelData } }
                    Btn { text: root.more ? "Less" : "More"; quiet: true; height: 50; ink: Theme.dim; onClicked: root.more = !root.more }
                    Btn { visible: App.anyChanged; text: "Reset"; quiet: true; height: 50; ink: Theme.dim; hint: "All settings back to automatic"; onClicked: App.resetSettings() }
                }
                Flow {
                    visible: root.more; width: vf.width; spacing: 8
                    Repeater { model: App.advancedKeys; SettingValue { key: modelData } }
                    LimitValue {}
                    Label { text: "Uses " + App.memoryText + (Qt.platform.os === "osx" ? "" : " GPU memory") + "\n" + App.diskText + " on disk"; color: Theme.dim; font.pixelSize: 13; lineHeight: 1.1; height: 50; leftPadding: 12; rightPadding: 8; verticalAlignment: Text.AlignVCenter }
                    Btn { visible: App.engineLoaded; text: "Unload model"; quiet: true; height: 50; ink: Theme.dim; active: !root.job.busy; hint: "Frees the memory. It also happens by itself after 5 minutes."; onClicked: App.unload() }
                }
            }
            }
            Rectangle { visible: vf.tight && vf.visible; x: vf.x + vf.width + 2; width: 4; radius: 2; color: Theme.dim; opacity: .6; height: Math.max(16, vf.height * vf.visibleArea.heightRatio); y: vf.y + vf.height * vf.visibleArea.yPosition }
            Row {                                                            // the fix tool
                id: tools; visible: root.fixing; x: -12; y: 2; spacing: 8; readonly property bool free: Fixer.info.state === "draw"; enabled: free; opacity: free ? 1 : .5
                Value { id: lb; label: "Fix length"; text: Fixer.info.length; onClicked: root.openMenu(lb, Fixer.lengths, Fixer.info.lengthIndex, i => Fixer.setLength(i), "Stops at scene changes.") }
                Btn { text: "Whole picture"; quiet: true; height: 50; ink: Theme.dim; onClicked: Fixer.wholePicture() }
            }
            Row {
                id: right; height: 54; spacing: 18; anchors.right: parent.right
                Label { visible: !root.fixing; text: App.partInfo.on ? App.partInfo.text + ", " + App.renderTime : App.renderTime.charAt(0).toUpperCase() + App.renderTime.slice(1); color: Theme.dim; font.pixelSize: 15; anchors.verticalCenter: parent.verticalCenter }
                Btn { visible: !root.fixing; text: App.partInfo.on ? "Render part" : "Render video"; hint: App.renderHint; primary: true; active: App.canPreview && !root.job.busy && acts.settled; anchors.verticalCenter: parent.verticalCenter; onClicked: Render.start() }
                Btn { visible: root.fixing; text: "Cancel"; quiet: true; active: tools.free; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.cancel() }
                Btn { visible: root.fixing; text: "Compare"; primary: true; active: tools.free && Fixer.info.ready; anchors.verticalCenter: parent.verticalCenter; onClicked: Fixer.make() }
            }
        }
    }

    Label { visible: !App.isOpen && App.buildText !== ""; text: App.buildText; color: Theme.dim; font.pixelSize: 13; anchors { horizontalCenter: parent.horizontalCenter; bottom: parent.bottom; bottomMargin: 24 } }

    Picker { z: 40; anchors { fill: parent; topMargin: head.height } visible: root.picking; property bool isControl: true }

    // ------------------------------------------------------------ closing while a render runs
    Ask {
        id: leaving; title: "A render is running"; firm: root.rd.state === "pausing"
        text: root.rd.state === "pausing" ? "Pausing..." : "It can keep going without this window. Open the app again to see its progress."
        Btn { anchors.verticalCenter: parent.verticalCenter; text: "Cancel"; quiet: true; active: root.rd.state !== "pausing"; onClicked: leaving.visible = false }
        Btn { anchors.verticalCenter: parent.verticalCenter; text: "Pause and close"; active: root.rd.state !== "pausing"; onClicked: Render.closing("pause") }
        Btn { anchors.verticalCenter: parent.verticalCenter; visible: root.rd.state === "running"; text: "Keep rendering"; primary: true; onClicked: Render.closing("keep") }
    }

    // ------------------------------------------------------------ closing with work on a video
    Ask {
        id: saving; property string what; title: "Save your work?"
        text: what + (Fixer.strip.state === "ready" ? " " + Fixer.strip.text + "." : "") + "\nThis won't delete the original or finished videos."
        Btn { anchors.verticalCenter: parent.verticalCenter; text: "Cancel"; quiet: true; onClicked: saving.visible = false }
        Btn { anchors.verticalCenter: parent.verticalCenter; text: "Delete work"; onClicked: { root.quitting = root.deleting = true; root.close() } }
        Btn { anchors.verticalCenter: parent.verticalCenter; id: saveBtn; text: "Save"; primary: true; onClicked: { root.quitting = true; root.close() } }
    }

    // ------------------------------------------------------------ the choices of a setting
    MouseArea { anchors.fill: parent; z: 60; visible: root.menuOwner !== null; onPressed: root.closeMenu(true); onWheel: root.closeMenu(true); property bool isControl: true }
    Rectangle {
        id: menu; z: 61; visible: root.menuOwner !== null; enabled: visible; color: Theme.panel; radius: 12; height: mc.height + 16
        property var options: []; property int index: 0; property int now: 0; property string help; property bool limit: false; property real above: 0; property real below: 0
        y: above - height - 8 >= 8 ? above - height - 8 : Math.max(8, Math.min(below + 8, root.height - height - 8))
        MouseArea { anchors.fill: parent }
        function move(d) { let i = index + d; while (i >= 0 && i < options.length && !options[i].ok) i += d; if (i >= 0 && i < options.length) index = i }
        function pick(i, mouse) { if (options[i] && options[i].ok) { const f = root.menuPick; root.closeMenu(mouse); f(i) } }
        Keys.onPressed: e => {
            e.accepted = true
            if (e.key === Qt.Key_Down) move(1)
            else if (e.key === Qt.Key_Up) move(-1)
            else if (e.key === Qt.Key_Return || e.key === Qt.Key_Enter || e.key === Qt.Key_Space) pick(index)
            else if (e.key === Qt.Key_Escape || e.key === Qt.Key_Tab) root.closeMenu()
            else e.accepted = false
        }
        Column {
            id: mc; x: 8; y: 8; width: parent.width - 16
            Label { visible: menu.help !== ""; text: menu.help; color: Theme.dim; width: parent.width; wrapMode: Text.Wrap; lineHeight: 1.1; leftPadding: 12; rightPadding: 12; topPadding: 6; bottomPadding: 10 }
            Column {
                visible: menu.limit; x: 12; width: parent.width - 24
                Label { text: App.limitInfo.text || ""; color: App.limitInfo.over ? Theme.amber : Theme.text; font.pixelSize: 15; font.weight: Font.DemiBold }
                LimitSlider { id: slider; width: parent.width }
            }
            Repeater {
                model: menu.options
                Rectangle {
                    width: mc.width; height: 34; radius: 7; color: modelData.ok && menu.index === index ? (menu.now === index ? "#30e2b04a" : Theme.button) : "transparent"
                    Label { x: 12; anchors.verticalCenter: parent.verticalCenter; text: modelData.text; font.pixelSize: 15; color: !modelData.ok ? "#80ffffff" : menu.now === index ? Theme.accentHover : Theme.text }
                    MouseArea { anchors.fill: parent; hoverEnabled: true; cursorShape: modelData.ok ? Qt.PointingHandCursor : Qt.ArrowCursor; onEntered: if (modelData.ok) menu.index = index; onClicked: menu.pick(index, true) }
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
        id: tip; z: 70; visible: false; color: Theme.panel; radius: 8; height: tipText.height + 18
        Label { id: tipText; x: 12; y: 9; width: tip.width - 24; wrapMode: Text.Wrap; lineHeight: 1.1 }
    }
}

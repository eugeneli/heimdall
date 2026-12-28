import QtQuick

Value {
    id: v; readonly property bool ok: !!App.limitInfo.ok
    visible: ok; label: "Memory limit"; text: ok ? App.limitInfo.text.replace(" (suggested)", "") : ""; changed: !!App.limitInfo.changed
    onClicked: root.openMenu(v, null, 0, null, "The most " + (Qt.platform.os === "osx" ? "" : "GPU ") + "memory the model may use. Above the suggested limit, rendering can slow down or fail.")
}

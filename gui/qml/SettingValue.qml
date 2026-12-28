import QtQuick

Value {
    id: v; property string key
    readonly property var s: { root.settingsTick; return App.setting(key) }
    label: s.label; text: s.text.replace(" (suggested)", ""); changed: s.changed
    onClicked: root.openMenu(v, s.options, s.index, i => App.choose(v.key, i), s.help)
}

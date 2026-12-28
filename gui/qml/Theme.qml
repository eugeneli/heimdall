pragma Singleton
import QtQuick

QtObject {
    readonly property color bg: "#0b0b0d"
    readonly property color panel: "#f51b1b1f"                      // boxes on top of something
    readonly property color shade: "#b0000000"                      // behind words on a picture
    readonly property color button: "#1cffffff"
    readonly property color buttonHover: "#30ffffff"
    readonly property color track: "#30ffffff"
    readonly property color text: "#ffffff"
    readonly property color dim: "#b4ffffff"
    readonly property color accent: "#e2b04a"
    readonly property color accentHover: "#ecc26a"
    readonly property color accentInk: "#241a08"
    readonly property color blue: "#378add"
    readonly property color amber: "#ef9f27"
    readonly property color fixed: "#97c459"
    readonly property string font: Qt.platform.os === "osx" ? Qt.application.font.family : "Segoe UI"
    readonly property int size: 14
}

pragma Singleton
import QtQuick

QtObject {
    readonly property color bg: "#151516"
    readonly property color panel: "#1d1d1f"
    readonly property color box: "#29292c"
    readonly property color button: "#2a2a2d"
    readonly property color buttonHover: "#353539"
    readonly property color line: "#303033"
    readonly property color edge: "#3a3a3e"
    readonly property color text: "#e9e9ea"
    readonly property color dim: "#a2a2a7"
    readonly property color accent: "#e2b04a"
    readonly property color accentHover: "#ecc26a"
    readonly property color accentInk: "#241a08"
    readonly property color blue: "#378add"
    readonly property color amber: "#ef9f27"
    readonly property color fixed: "#97c459"
    readonly property string font: Qt.platform.os === "osx" ? Qt.application.font.family : "Segoe UI"
    readonly property int size: 13
}

import QtQuick

// one icon of the set in gui/icons, drawn again for the screen's scaling
Image { property string name; property string tone; property int px: 18; source: "../icons/" + name + tone + ".svg"; width: px; height: px; sourceSize: Qt.size(px, px) }

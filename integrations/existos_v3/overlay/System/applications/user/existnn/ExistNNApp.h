#pragma once

class UI_Display;

enum ExistNNExit {
    EXISTNN_HOME     = 0,
    EXISTNN_CALC     = 1,
    EXISTNN_SHUTDOWN = 2
};

int RunExistNNApp(UI_Display *display);

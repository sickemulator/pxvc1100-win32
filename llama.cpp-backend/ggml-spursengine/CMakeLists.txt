ggml_add_backend_library(ggml-spursengine
    ggml-spursengine.cpp
    C:/SpursEngine/Projects/pxvc1100-win32/src/ggml_spursengine.cpp
)
target_include_directories(ggml-spursengine PRIVATE
    .
    C:/SpursEngine/Projects/pxvc1100-win32/include
)
target_link_libraries(ggml-spursengine PRIVATE setupapi)
target_compile_definitions(ggml-spursengine PRIVATE GGML_USE_SPURSENGINE)

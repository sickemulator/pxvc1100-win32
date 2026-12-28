ggml_add_backend_library(ggml-spursengine
    ggml-spursengine.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../src/ggml_spursengine.cpp
)
target_include_directories(ggml-spursengine PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/../../include
)
target_link_libraries(ggml-spursengine PRIVATE setupapi)
target_compile_definitions(ggml-spursengine PRIVATE GGML_USE_SPURSENGINE)
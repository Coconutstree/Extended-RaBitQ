set (CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

add_executable(create_index create_index.cpp)
add_executable(test_search test_search.cpp)
add_executable(create_ldp_index create_ldp_index.cpp)
add_executable(test_ldp_search test_ldp_search.cpp)
add_executable(test_ldp_sketch_unit test_ldp_sketch_unit.cpp)

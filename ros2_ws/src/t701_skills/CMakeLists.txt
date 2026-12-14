cmake_minimum_required(VERSION 3.8)
project(t701_skills)
find_package(ament_cmake REQUIRED)
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/moveit_gateway.py
        DESTINATION lib/${PROJECT_NAME} RENAME skill_server)
ament_package()

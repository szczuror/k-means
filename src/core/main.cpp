#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s data_format computation_method input_file output_file\n",
                     argv[0]);
        return 1;
    }
    return 0;
}

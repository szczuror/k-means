// KMeansVis data_format computation_method input_file output_file
// same as KMeans but d = 3 only, opens a 3D window after saving

#include "core/app.h"
#include "vis/vis.h"

int main(int argc, char** argv) {
    AppOptions opt;
    opt.name = "KMeansVis";
    opt.required_dim = 3;
    opt.after_save = show_clusters;
    return app_main(argc, argv, opt);
}

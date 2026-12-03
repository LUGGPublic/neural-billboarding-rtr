add_mandrill_executable(NeuralBillboarding)

target_sources(NeuralBillboarding
	PRIVATE
		"CloudBillboard.cpp"
		"MLP.cpp"
		"NeuralBillboard.cpp"
		"NeuralBillboarding.cpp"
		"SkyAtmosphere.cpp"
		"TreeBillboard.cpp"
)

# Terrain, environment map and trained models, see the top-level CMakeLists.txt
target_compile_definitions(NeuralBillboarding PRIVATE RES_DIR="${CMAKE_SOURCE_DIR}/res")

add_shaders(NeuralBillboarding
	"Arrow.frag"
	"BillboardCloud.frag"
	"BillboardCloud.vert"
	"BillboardTree.frag"
	"BillboardTree.vert"
	"Environment.frag"
	"Fullscreen.vert"
	"Ground.frag"
	"Ground.vert"
	"Sky.frag"
	"SkyMultiScatter.comp"
	"SkyTransmittance.comp"
	"SkyView.comp"
	"VertexShader.vert"
)

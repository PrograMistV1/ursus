use crate::common::vertex_shader;
use rspirv::binary::{Assemble, Disassemble};
use rstest::rstest;
use std::io::Write;
use std::process::Command;
use tempfile::Builder;
use ursus_shader_ir::lower::lower;
use ursus_shader_ir::shader::{InterfaceVar, Shader};
use ursus_shader_ir::validate::validate;
use ursus_shader_ir::{BuiltinVar, Expr, PushConstantDesc, Type, vec4};

fn lower_vertex(shader: &Shader) -> rspirv::dr::Module {
    let typed_shader =
        validate(shader).unwrap_or_else(|err| panic!("vertex shader should type-check, got validation error: {err}"));
    lower(&typed_shader)
}

fn assert_spirv_val_passes(module: &rspirv::dr::Module) {
    let version = Command::new("spirv-val")
        .arg("--version")
        .output()
        .expect("spirv-val not found on PATH: install the Vulkan SDK or add spirv-val to PATH");
    assert!(version.status.success(), "spirv-val --version failed:\n{}", String::from_utf8_lossy(&version.stderr));

    let words = module.assemble();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut file = Builder::new().suffix(".spv").tempfile().expect("failed to create temp file");
    let path = file.path().to_path_buf();
    file.write_all(&bytes).expect("failed to write .spv bytes");

    let output = Command::new("spirv-val")
        .arg(&path)
        .args(["--target-env", "vulkan1.3"])
        .output()
        .expect("failed to run spirv-val");

    assert!(
        output.status.success(),
        "spirv-val rejected the generated module:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn constant_vertex_shader_passes_spirv_val() {
    let shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[test]
fn vertex_disassembly_has_vertex_model_and_position_builtin() {
    let shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    let module = lower_vertex(&shader);
    let text = module.disassemble();

    assert!(text.contains("OpEntryPoint Vertex"), "missing Vertex entry point:\n{text}");
    assert!(text.contains("OpTypeFloat 32"), "missing float type:\n{text}");
    assert!(text.contains("OpTypeVector"), "missing vec4 type:\n{text}");
    assert!(text.contains("BuiltIn Position"), "missing Position decoration:\n{text}");
    assert!(text.contains("OpCompositeConstruct"), "missing vec4 construction:\n{text}");
    assert!(text.contains("OpStore"), "missing store to output variable:\n{text}");
    assert!(text.contains("OpFunctionEnd"), "missing function end:\n{text}");
    assert!(!text.contains("OpExecutionMode"), "unexpected execution mode in vertex shader:\n{text}");
}

#[test]
fn vertex_disassembly_has_no_origin_upper_left() {
    let shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    let module = lower_vertex(&shader);
    let text = module.disassemble();

    assert!(!text.contains("OriginUpperLeft"), "unexpected OriginUpperLeft execution mode in vertex shader:\n{text}");
}

// TODO(vertex-builtins): VertexIndex is Int and can't be read into a Vec4 yet.
// Re-enable once Int->Float conversion exists.
#[ignore = "needs Int->Float conversion"]
#[test]
fn vertex_reading_vertex_index_passes_spirv_val() {
    let shader = vertex_shader(vec4!(Expr::Builtin(BuiltinVar::VertexIndex)), vec![]);
    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[test]
fn vertex_with_push_constant_passes_spirv_val() {
    let push_constant = PushConstantDesc::new(&[("some_field", Type::Float)]);
    let field_expr = push_constant.field("some_field");
    let mut shader = vertex_shader(vec4!(field_expr), vec![]);
    shader.push_constant = Some(push_constant);

    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[test]
fn vertex_input_used_in_position_passes_spirv_val() {
    let mut shader = vertex_shader(vec4!(Expr::InputRef("position")), vec![]);
    shader.inputs = vec![InterfaceVar { name: "position", ty: Type::Vec4, location: 0 }];

    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[test]
fn vertex_input_is_declared_with_location_decoration() {
    let mut shader = vertex_shader(vec4!(Expr::InputRef("position")), vec![]);
    shader.inputs = vec![InterfaceVar { name: "position", ty: Type::Vec4, location: 0 }];

    let module = lower_vertex(&shader);
    let text = module.disassemble();

    assert!(
        text.lines().any(|line| line.contains("OpDecorate") && line.contains("Location 0")),
        "missing Location 0 decoration:\n{text}"
    );
}

#[test]
fn vertex_varying_is_declared_with_location_decoration() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec4!(Expr::Constant(1.0)))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });

    let module = lower_vertex(&shader);
    let text = module.disassemble();

    assert!(
        text.lines().any(|line| line.contains("OpDecorate") && line.contains("Location 0")),
        "missing Location 0 decoration for varying:\n{text}"
    );
}

#[test]
fn vertex_varying_vec4_passes_spirv_val() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec4!(Expr::Constant(1.0)))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });

    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[rstest]
#[case::int(Type::Int, true)]
#[case::uint(Type::UInt, true)]
#[case::uvec2(Type::UVec2, true)]
#[case::float(Type::Float, false)]
fn vertex_varying_flat_decoration_matches_type(#[case] ty: Type, #[case] expect_flat: bool) {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("some_varying", Expr::InputRef("some_varying"))]);
    shader.inputs.push(InterfaceVar { name: "some_varying", ty, location: 0 });
    shader.outputs.push(InterfaceVar { name: "some_varying", ty, location: 0 });

    let module = lower_vertex(&shader);
    let text = module.disassemble();
    let has_flat = text.lines().any(|line| line.contains("OpDecorate") && line.contains("Flat"));

    assert_eq!(has_flat, expect_flat, "Flat decoration mismatch for {ty:?} varying:\n{text}");
}

#[test]
fn vertex_varyings_are_stored_after_position() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec4!(Expr::Constant(1.0)))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });

    let module = lower_vertex(&shader);
    let text = module.disassemble();

    let position_store_index = text
        .lines()
        .position(|line| line.contains("OpDecorate") && line.contains("BuiltIn Position"))
        .and_then(|decorate_index| {
            let position_id = text.lines().nth(decorate_index).unwrap().split_whitespace().nth(1).unwrap();
            text.lines()
                .position(|line| line.contains("OpStore") && line.split_whitespace().nth(1) == Some(position_id))
        });

    let color_store_index = text
        .lines()
        .position(|line| line.contains("OpDecorate") && line.contains("Location 0"))
        .and_then(|decorate_index| {
            let color_id = text.lines().nth(decorate_index).unwrap().split_whitespace().nth(1).unwrap();
            text.lines().position(|line| line.contains("OpStore") && line.split_whitespace().nth(1) == Some(color_id))
        });

    assert!(
        position_store_index.is_some() && color_store_index.is_some(),
        "missing OpStore for Position or color:\n{text}"
    );
    assert!(position_store_index < color_store_index, "color varying is stored before Position:\n{text}");
}

#[test]
fn vertex_varying_reading_input_passes_spirv_val() {
    let mut shader = vertex_shader(vec4!(Expr::InputRef("position")), vec![("color", Expr::InputRef("color"))]);
    shader.inputs.push(InterfaceVar { name: "position", ty: Type::Vec4, location: 0 });
    shader.inputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 1 });
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 1 });

    assert_spirv_val_passes(&lower_vertex(&shader));
}

#[test]
fn vertex_varying_location_comes_from_output_declaration() {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Decoration, Op, StorageClass};

    let mut shader = vertex_shader(
        vec4!(Expr::Constant(1.0)),
        vec![
            ("position", Expr::InputRef("position")),
            ("color", Expr::InputRef("color")),
        ],
    );
    shader.inputs.push(InterfaceVar { name: "position", ty: Type::Vec3, location: 2 });
    shader.inputs.push(InterfaceVar { name: "color", ty: Type::Vec2, location: 1 });
    shader.outputs.push(InterfaceVar { name: "position", ty: Type::Vec3, location: 5 });
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec2, location: 7 });

    let module = lower_vertex(&shader);
    let g = &module.types_global_values;

    let float_id = g
        .iter()
        .find(|i| i.class.opcode == Op::TypeFloat)
        .unwrap()
        .result_id
        .expect("float type must be declared in SPIR-V module");
    let vec2_id = g
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypeVector
                && i.operands[0] == Operand::IdRef(float_id)
                && i.operands[1] == Operand::LiteralBit32(2)
        })
        .unwrap()
        .result_id
        .expect("vec2 type must be declared in SPIR-V module");
    let vec3_id = g
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypeVector
                && i.operands[0] == Operand::IdRef(float_id)
                && i.operands[1] == Operand::LiteralBit32(3)
        })
        .unwrap()
        .result_id
        .expect("vec3 type must be declared in SPIR-V module");

    let color_ptr = g
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypePointer
                && i.operands[0] == Operand::StorageClass(StorageClass::Output)
                && i.operands[1] == Operand::IdRef(vec2_id)
        })
        .unwrap()
        .result_id
        .expect("color type must be declared in SPIR-V module");
    let position_ptr = g
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypePointer
                && i.operands[0] == Operand::StorageClass(StorageClass::Output)
                && i.operands[1] == Operand::IdRef(vec3_id)
        })
        .unwrap()
        .result_id
        .expect("position type must be declared in SPIR-V module");

    let color_var = g
        .iter()
        .find(|i| i.class.opcode == Op::Variable && i.result_type == Some(color_ptr))
        .unwrap()
        .result_id
        .expect("OpVariable for the color varying (Output vec2) must have a result id");
    let position_var = g
        .iter()
        .find(|i| i.class.opcode == Op::Variable && i.result_type == Some(position_ptr))
        .unwrap()
        .result_id
        .expect("OpVariable for the position varying (Output vec3) must have a result id");

    let location_of = |var: u32| {
        module
            .annotations
            .iter()
            .find(|a| {
                a.class.opcode == Op::Decorate
                    && a.operands[0] == Operand::IdRef(var)
                    && a.operands[1] == Operand::Decoration(Decoration::Location)
            })
            .map(|a| a.operands[2].clone())
    };

    assert_eq!(location_of(color_var), Some(Operand::LiteralBit32(7)), "color: location must come from outputs");
    assert_eq!(location_of(position_var), Some(Operand::LiteralBit32(5)), "position: location must come from outputs");
}

use rspirv::binary::{Assemble, Disassemble};
use std::io::Write;
use std::process::Command;
use tempfile::Builder;
use ursus_shader_ir::lower::lower;
use ursus_shader_ir::shader::TypedStage::Vertex;
use ursus_shader_ir::shader::{InterfaceVar, Shader, StageData};
use ursus_shader_ir::validate::{ValidationError, validate};
use ursus_shader_ir::{BuiltinVar, Expr, PushConstantDesc, Type, vec3, vec4};

/// Creates a vertex shader with the specified position expression. All other fields start empty and can be set after creation.
fn vertex_shader(position: Expr, varyings: Vec<(&'static str, Expr)>) -> Shader {
    Shader {
        bindings: vec![],
        inputs: vec![],
        outputs: vec![],
        push_constant: None,
        stage: StageData::Vertex { position, varyings },
    }
}

fn lower_vertex(shader: &Shader) -> rspirv::dr::Module {
    let typed_shader =
        validate(shader).unwrap_or_else(|err| panic!("vertex shader should type-check, got validation error: {err}"));
    lower(&typed_shader)
}

fn assert_spirv_val_passes(module: &rspirv::dr::Module) {
    let Ok(spirv_val_check) = Command::new("spirv-val").arg("--version").output() else {
        eprintln!("spirv-val not found on PATH, skipping validation test");
        return;
    };
    if !spirv_val_check.status.success() {
        eprintln!("spirv-val --version failed, skipping validation test");
        return;
    }

    let words = module.assemble();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut file = Builder::new().suffix(".spv").tempfile().expect("failed to create temp file");
    let path = file.path().to_path_buf();
    file.write_all(&bytes).expect("failed to write .spv bytes");

    let output = Command::new("spirv-val").arg(&path).output().expect("failed to run spirv-val");

    assert!(
        output.status.success(),
        "spirv-val rejected the generated module:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

// ---------- validate ----------

#[test]
fn vertex_position_vec4_is_accepted() {
    let shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    let typed_shader = validate(&shader).expect("vertex shader with Vec4 position should type-check");

    let position = match typed_shader.stage {
        Vertex { position, .. } => position,
        _ => panic!("expected vertex shader, got {:?}", typed_shader.stage),
    };
    assert_eq!(position.ty, Type::Vec4, "vertex position must be Vec4");
}

#[test]
fn vertex_position_vec3_is_rejected() {
    let shader = vertex_shader(vec3!(Expr::Constant(1.0)), vec![]);
    let err = validate(&shader).expect_err("vertex shader with Vec3 position should fail type-check");
    assert!(matches!(err, ValidationError::OutputTypeMismatch { expected: Type::Vec4, got: Type::Vec3 }));
}

#[test]
fn vertex_position_float_is_rejected() {
    let shader = vertex_shader(Expr::Constant(1.0), vec![]);
    let err = validate(&shader).expect_err("vertex shader with Float position should fail type-check");
    assert!(matches!(err, ValidationError::OutputTypeMismatch { expected: Type::Vec4, got: Type::Float }));
}

#[test]
fn vertex_position_inner_error_is_propagated() {
    let shader = vertex_shader(Expr::BindingRef("does_not_exist"), vec![]);
    let err = validate(&shader).expect_err("vertex shader with unknown BindingRef should fail type-check");
    assert!(matches!(err, ValidationError::UnknownBinding { .. }));
}

#[test]
fn vertex_shader_with_push_constant_is_accepted() {
    let push_constant = PushConstantDesc::new(&[("some_field", Type::Float)]);
    let field_expr = push_constant.field("some_field");
    let mut shader = vertex_shader(vec4!(field_expr), vec![]);
    shader.push_constant = Some(push_constant);

    let typed_shader = validate(&shader).expect("vertex shader with push constant position should type-check");

    let position = match typed_shader.stage {
        Vertex { position, .. } => position,
        _ => panic!("expected vertex shader, got {:?}", typed_shader.stage),
    };
    assert_eq!(position.ty, Type::Vec4, "vertex position must be Vec4");
}

#[test]
fn vertex_shader_with_duplicate_input_names_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "position", ty: Type::Vec3, location: 1 },
    ];
    let err = validate(&shader).expect_err("vertex shader with duplicate input names should fail type-check");
    assert!(matches!(err, ValidationError::DuplicateInterfaceName { name: "position" }), "got {err:?}");
}

#[test]
fn vertex_shader_with_duplicate_output_names_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.outputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "position", ty: Type::Vec3, location: 1 },
    ];
    let err = validate(&shader).expect_err("vertex shader with duplicate output names should fail type-check");
    assert!(matches!(err, ValidationError::DuplicateInterfaceName { name: "position" }), "got {err:?}");
}

#[test]
fn vertex_shader_with_duplicate_input_locations_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "color", ty: Type::Vec3, location: 0 },
    ];
    let err = validate(&shader).expect_err("vertex shader with duplicate locations should fail type-check");
    assert!(matches!(err, ValidationError::DuplicateInterfaceLocation { location: 0 }), "got {err:?}");
}

#[test]
fn vertex_shader_with_duplicate_output_locations_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.outputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "color", ty: Type::Vec3, location: 0 },
    ];
    let err = validate(&shader).expect_err("vertex shader with duplicate locations should fail type-check");
    assert!(matches!(err, ValidationError::DuplicateInterfaceLocation { location: 0 }), "got {err:?}");
}

#[test]
fn vertex_shader_with_sampler_input_type_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![InterfaceVar { name: "position", ty: Type::Sampler2D, location: 0 }];
    let err = validate(&shader).expect_err("vertex shader with invalid input type should fail type-check");
    assert!(matches!(err, ValidationError::InvalidInterfaceType { .. }), "got {err:?}");
}

#[test]
fn vertex_shader_with_sampler_output_type_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.outputs = vec![InterfaceVar { name: "position", ty: Type::Sampler2D, location: 0 }];
    let err = validate(&shader).expect_err("vertex shader with invalid output type should fail type-check");
    assert!(matches!(err, ValidationError::InvalidInterfaceType { .. }), "got {err:?}");
}

#[test]
fn vertex_shader_with_bool_input_type_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![InterfaceVar { name: "position", ty: Type::Bool, location: 0 }];
    let err = validate(&shader).expect_err("vertex shader with invalid input type should fail type-check");
    assert!(matches!(err, ValidationError::InvalidInterfaceType { .. }), "got {err:?}");
}

#[test]
fn vertex_shader_with_bool_output_type_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.outputs = vec![InterfaceVar { name: "position", ty: Type::Bool, location: 0 }];
    let err = validate(&shader).expect_err("vertex shader with invalid output type should fail type-check");
    assert!(matches!(err, ValidationError::InvalidInterfaceType { .. }), "got {err:?}");
}

#[test]
fn vertex_input_and_output_with_same_name_and_location_are_accepted() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![InterfaceVar { name: "position", ty: Type::Vec3, location: 0 }];
    shader.outputs = vec![InterfaceVar { name: "position", ty: Type::Vec3, location: 0 }];
    validate(&shader).expect("vertex shader with input and output sharing name/location should type-check");
}

#[test]
fn vertex_shader_with_valid_interface_is_accepted() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![]);
    shader.inputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "color", ty: Type::Vec4, location: 1 },
    ];
    shader.outputs = vec![
        InterfaceVar { name: "position", ty: Type::Vec3, location: 0 },
        InterfaceVar { name: "color", ty: Type::Vec4, location: 1 },
    ];
    validate(&shader).expect("vertex shader with valid interface should type-check");
}

// ---------- lower ----------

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

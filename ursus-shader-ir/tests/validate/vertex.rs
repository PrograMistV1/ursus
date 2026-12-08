use ursus_shader_ir::shader::InterfaceVar;
use ursus_shader_ir::shader::TypedStage::Vertex;
use ursus_shader_ir::validate::{ValidationError, validate};
use ursus_shader_ir::{Expr, Shader, StageData, Type, vec3, vec4};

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

#[test]
fn vertex_varying_with_matching_type_is_accepted() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec4!(Expr::Constant(1.0)))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });
    validate(&shader).expect("vertex shader with matching varying type should type-check");
}

#[test]
fn vertex_varying_with_undeclared_output_is_rejected() {
    let shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec4!(Expr::Constant(1.0)))]);
    let err = validate(&shader).expect_err("vertex shader with undeclared varying output should fail type-check");
    assert!(matches!(err, ValidationError::UnknownOutput { name: "color" }), "got {err:?}");
}

#[test]
fn vertex_varying_with_mismatched_type_is_rejected() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", vec3!(Expr::Constant(1.0)))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });
    let err = validate(&shader).expect_err("vertex shader with mismatched varying type should fail type-check");
    assert!(
        matches!(err, ValidationError::OutputTypeMismatch { expected: Type::Vec4, got: Type::Vec3 }),
        "got {err:?}"
    );
}

#[test]
fn vertex_varying_inner_error_is_propagated() {
    let mut shader = vertex_shader(vec4!(Expr::Constant(1.0)), vec![("color", Expr::BindingRef("does_not_exist"))]);
    shader.outputs.push(InterfaceVar { name: "color", ty: Type::Vec4, location: 0 });
    let err = validate(&shader).expect_err("vertex shader with unknown BindingRef in varying should fail type-check");
    assert!(matches!(err, ValidationError::UnknownBinding { .. }), "got {err:?}");
}

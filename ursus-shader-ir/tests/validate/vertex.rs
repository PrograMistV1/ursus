use crate::common::vertex_shader;
use rstest::rstest;
use ursus_shader_ir::shader::InterfaceVar;
use ursus_shader_ir::shader::TypedStage::Vertex;
use ursus_shader_ir::validate::{ValidationError, validate};
use ursus_shader_ir::{Expr, Type, vec3, vec4};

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

#[rstest]
#[case::vec3(vec3!(Expr::Constant(1.0)), Type::Vec3)]
#[case::float(Expr::Constant(1.0), Type::Float)]
fn vertex_position_must_be_vec4(#[case] position: Expr, #[case] got: Type) {
    let shader = vertex_shader(position, vec![]);
    let err = validate(&shader).expect_err("vertex shader with non-Vec4 position should fail type-check");
    assert_eq!(err, ValidationError::OutputTypeMismatch { expected: Type::Vec4, got });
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

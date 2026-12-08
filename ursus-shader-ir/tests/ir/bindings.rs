use ursus_shader_ir::validate::{ValidationError, validate};
use ursus_shader_ir::{Expr, Shader, StageData, sampler2d, vec2};

fn shader_with_output(output: Expr) -> Shader {
    Shader {
        bindings: vec![],
        inputs: vec![],
        outputs: vec![],
        push_constant: None,
        stage: StageData::Fragment { output },
    }
}

#[test]
fn unknown_binding_reference_is_rejected() {
    let invalid = sampler2d(Expr::BindingRef("does_not_exist"), vec2!(Expr::Constant(0.0)));

    let shader = shader_with_output(invalid);
    let err = validate(&shader).expect_err("referencing an undeclared binding should fail");
    assert!(matches!(err, ValidationError::UnknownBinding { name: "does_not_exist" }));
}

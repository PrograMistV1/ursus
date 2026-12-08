use ursus_shader_ir::validate::{ValidationError, validate};
use ursus_shader_ir::{Expr, Shader, StageData, Type};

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
fn push_constant_field_without_a_declared_block_is_rejected() {
    let invalid = Expr::PushConstantField { offset: 0, ty: Type::Float };

    let shader = shader_with_output(invalid); // push_constant: None
    let err = validate(&shader).expect_err("referencing a push constant field with no block declared should fail");
    assert!(matches!(err, ValidationError::NoPushConstantBlock));
}

use ursus_shader_ir::Expr;
use ursus_shader_ir::shader::{Shader, StageData};

/// Creates a vertex shader with the specified position and varyings. Bindings, interface and push constants start empty.
pub fn vertex_shader(position: Expr, varyings: Vec<(&'static str, Expr)>) -> Shader {
    Shader {
        bindings: vec![],
        inputs: vec![],
        outputs: vec![],
        push_constant: None,
        stage: StageData::Vertex { position, varyings },
    }
}

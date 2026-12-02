use crate::expr::Expr;
use crate::types::Type;
use crate::validate::TypedExpr;
use std::fmt::Debug;

#[derive(Debug)]
pub enum StageData {
    Fragment {
        output: Expr,
    },
    Vertex {
        position: Expr,
        varyings: Vec<(&'static str, Expr)>,
    },
    Compute,
    Geometry,
    TessellationControl,
    TessellationEvaluation,
}

#[derive(Debug)]
pub enum TypedStage {
    Fragment {
        output: TypedExpr,
    },
    Vertex {
        position: TypedExpr,
        varyings: Vec<(&'static str, TypedExpr)>,
    },
    Compute,
    Geometry,
    TessellationControl,
    TessellationEvaluation,
}

/// A complete shader: resources shared by all stages (bindings and the push
/// constant block) plus the stage-specific data in [`StageData`].
#[derive(Debug)]
pub struct Shader {
    pub bindings: Vec<(&'static str, Binding)>,
    pub inputs: Vec<InterfaceVar>,
    pub outputs: Vec<InterfaceVar>,
    pub push_constant: Option<PushConstantDesc>,
    pub stage: StageData,
}

impl Shader {
    /// Looks up a resource binding by name in `Shader::bindings`.
    ///
    /// Returns `None` if no binding with this name is declared. The lookup is by
    /// name only, not by set or binding number. Names are unique in a shader that
    /// has passed `validate`; on an unvalidated shader this method does not check
    /// uniqueness.
    pub fn binding(&self, name: &str) -> Option<&Binding> {
        self.bindings.iter().find(|(n, _)| *n == name).map(|(_, binding)| binding)
    }

    /// Looks up an input variable by name in `Shader::inputs`.
    ///
    /// Returns `None` if no input with this name is declared. The lookup is by
    /// name only, not by location. Names are unique in a shader that has passed
    /// `validate`; on an unvalidated shader this method does not check uniqueness.
    pub fn input(&self, name: &str) -> Option<&InterfaceVar> {
        self.inputs.iter().find(|v| v.name == name)
    }

    /// Looks up an output variable by name in `Shader::outputs`.
    ///
    /// Returns `None` if no output with this name is declared. The lookup is by
    /// name only, not by location. Names are unique in a shader that has passed
    /// `validate`; on an unvalidated shader this method does not check uniqueness.
    pub fn output(&self, name: &str) -> Option<&InterfaceVar> {
        self.outputs.iter().find(|v| v.name == name)
    }
}

#[derive(Debug)]
pub struct TypedShader<'a> {
    pub shader: &'a Shader,
    pub stage: TypedStage,
}

/// A single resource binding, e.g.
/// `layout (set = 0, binding = 0) uniform sampler2D hdrInput`.
#[derive(Debug, Clone, Copy)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
}

/// A single interface variable, e.g. `layout (location = 0) in vec4 position`.
#[derive(Debug, Clone, Copy)]
pub struct InterfaceVar {
    pub name: &'static str,
    pub ty: Type,
    pub location: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    CombinedImageSampler2D,
}

/// One field of the shader's push constant block, in declaration order.
#[derive(Debug, Clone, Copy)]
pub struct PushConstantFieldDesc {
    pub name: &'static str,
    pub offset: u32,
    pub ty: Type,
}

#[derive(Debug, Clone)]
pub struct PushConstantDesc {
    pub fields: Vec<PushConstantFieldDesc>,
}

impl PushConstantDesc {
    /// Builds a push constant block description from `(name, ty)` pairs,
    /// computing offsets in declaration order. No std430/std140 alignment
    /// padding applied yet - only tightly-packed scalar/vector fields are
    /// supported.
    pub fn new(fields: &[(&'static str, Type)]) -> Self {
        let mut offset = 0u32;
        let fields = fields
            .iter()
            .map(|&(name, ty)| {
                let field = PushConstantFieldDesc { name, offset, ty };
                offset += ty.component_byte_size() * ty.component_count();
                field
            })
            .collect();
        Self { fields }
    }

    /// Builds an `Expr::PushConstantField` node referencing the field named
    /// `name`. Panics if no field with that name was declared.
    pub fn field(&self, name: &str) -> Expr {
        let field = self
            .fields
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("PushConstantDesc::field: no field named '{name}' in push constant block"));
        Expr::PushConstantField { offset: field.offset, ty: field.ty }
    }

    pub fn size(&self) -> u32 {
        self.fields.last().map_or(0, |f| f.offset + f.ty.component_byte_size() * f.ty.component_count())
    }
}

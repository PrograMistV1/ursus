use ursus_shader_ir::StageData::Fragment;
use ursus_shader_ir::shader::TypedStage;
use ursus_shader_ir::{
    Binding, BindingKind, BuiltinVar, Expr, PushConstantDesc, Shader, Type, clamp, pow, sampler2d, validate::validate,
    vec3, vec4,
};

fn aces_inline(x: Expr) -> Expr {
    let a = vec3!(Expr::Constant(2.51));
    let b = vec3!(Expr::Constant(0.03));
    let c = vec3!(Expr::Constant(2.43));
    let d = vec3!(Expr::Constant(0.59));
    let e = vec3!(Expr::Constant(0.14));

    let numerator = x.clone() * ((a * x.clone()) + b);
    let denominator = (x.clone() * ((c * x) + d)) + e;
    let ratio = numerator / denominator;

    clamp(ratio, vec3!(Expr::Constant(0.0)), vec3!(Expr::Constant(1.0)))
}

fn build_post_process() -> Shader {
    let push_constant = PushConstantDesc::new(&[
        ("texel_size", Type::Vec2),
        ("exposure", Type::Float),
        ("flags", Type::UInt),
    ]);

    let hdr_input_binding = ("hdrInput", Binding { set: 0, binding: 0, kind: BindingKind::CombinedImageSampler2D });

    let uv = Expr::Builtin(BuiltinVar::FragCoord).xy() * push_constant.field("texel_size");
    let hdr = sampler2d(Expr::BindingRef("hdrInput"), uv).rgb();
    let tonemapped = aces_inline(hdr * vec3!(push_constant.field("exposure")));

    let gamma_corrected = pow(tonemapped, vec3!(Expr::Constant(1.0 / 2.2)));

    let output = vec4!(gamma_corrected, Expr::Constant(1.0));

    Shader {
        bindings: vec![hdr_input_binding],
        inputs: vec![],
        outputs: vec![],
        push_constant: Some(push_constant),
        stage: Fragment { output },
    }
}

#[test]
fn post_process_type_checks_to_vec4() {
    let shader = build_post_process();
    let typed_shader = validate(&shader).expect("post_process.frag IR tree should type-check");
    let output = match typed_shader.stage {
        TypedStage::Fragment { output } => output,
        _ => panic!("post_process.frag should be a fragment shader"),
    };
    assert_eq!(output.ty, Type::Vec4);
}

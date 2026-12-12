from typing import Any, Dict, Optional, List, NamedTuple

import jinja2


class ConfigTemplateLoader(jinja2.BaseLoader):
    """自定义Jinja2模板加载器，支持全局和模块模板交叉引用"""

    def __init__(self, config_dict: Dict[str, Any]):
        self.global_templates = (config_dict or {}).get('template', {})
        self.modules = (config_dict or {}).get('module', {})
        self._version = 0

    def get_source(self, environment, template):
        """
        获取模板源码
        template 可以是:
        - 'header' -> 全局模板
        - 'module/task_planner/user' -> 模块task_planner的user模板
        """
        version = self._version
        if template in self.global_templates:
            source = self.global_templates[template]
            return source, template, lambda: version == self._version
        elif template.startswith('module/'):
            # 模块模板: module/{module_name}/{template_name}
            parts = template.split('/')
            module_name = parts[1]
            template_name = parts[2]
            module_config = self.modules.get(module_name, {})
            if template_name in module_config.get('template', {}):
                source = module_config['template'][template_name]
                return source, template, lambda: version == self._version
        raise jinja2.TemplateNotFound(template)

    def update_config(self, config_dict: Dict[str, Any]):
        """按 [template] / [module] 分区合并配置（仅一层）"""
        self.global_templates.update(config_dict.get('template', {}))
        self.modules.update(config_dict.get('module', {}))
        self._version += 1

    def __contains__(self, item):
        if item in self.global_templates:
            return True
        elif item.startswith('module/'):
            parts = item.split('/')
            module_name = parts[1]
            template_name = parts[2]
            return template_name in self.modules.get(module_name, {}).get('template', {})
        return False

    def list_templates(self):
        """列出所有可用模板（调试用）"""
        templates = list(self.global_templates.keys())
        for module_name, module_config in self.modules.items():
            for template_name in module_config.get('template', {}).keys():
                templates.append(f"module/{module_name}/{template_name}")
        return templates


class PromptTemplates(NamedTuple):
    """命名模板集合"""
    template_loader: ConfigTemplateLoader
    jinja_env: jinja2.Environment

    @classmethod
    def from_config(cls, config_dict: Optional[Dict[str, Any]] = None) -> 'PromptTemplates':
        """从配置创建模板集合，缺省时为空配置"""
        template_loader = ConfigTemplateLoader(config_dict or {})
        jinja_env = jinja2.Environment(loader=template_loader, autoescape=False)
        return cls(template_loader=template_loader, jinja_env=jinja_env)

    def update_config(self, config_dict: Dict[str, Any]):
        """按 [template] / [module] 分区合并配置（仅一层）"""
        self.template_loader.update_config(config_dict)

    def has_template(self, template_name: str) -> bool:
        return template_name in self.template_loader

    def render_template(self, template_name: str, **kwargs) -> str:
        """渲染命名模板"""
        return self.jinja_env.get_template(template_name).render(**kwargs)

    def list_templates(self) -> List[str]:
        """列出所有可用模板"""
        return self.template_loader.list_templates()

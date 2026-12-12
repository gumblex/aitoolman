import unittest

import jinja2

from aitoolman.app import LLMApplication
from aitoolman.template import PromptTemplates


BASE_CONFIG = {
    'template': {
        'header': 'HEADER',
        'common_blocks': '{% macro greet(name) %}Hi {{ name }}{% endmacro %}',
        'greeting': 'Hello, {{ name }}!',
        'with_include': "{% include 'header' %}:{{ name }}",
        'with_import': "{% import 'common_blocks' as common %}{{ common.greet(name) }}",
    },
    'module': {
        'task_planner': {
            'model': 'test_model',
            'template': {
                'system': "Planner system ({% include 'header' %})",
                'user': 'Plan: {{ task }}',
            },
        },
    },
}


class PromptTemplatesFromConfigTest(unittest.TestCase):
    def test_from_config_none_creates_empty_instance(self):
        templates = PromptTemplates.from_config()
        self.assertFalse(templates.has_template('greeting'))
        self.assertEqual([], templates.list_templates())

    def test_from_config_renders_global_template(self):
        templates = PromptTemplates.from_config(BASE_CONFIG)
        self.assertEqual('Hello, World!', templates.render_template('greeting', name='World'))

    def test_from_config_renders_module_template(self):
        templates = PromptTemplates.from_config(BASE_CONFIG)
        self.assertEqual('Plan: build', templates.render_template(
            'module/task_planner/user', task='build'))


class HasTemplateTest(unittest.TestCase):
    def setUp(self):
        self.templates = PromptTemplates.from_config(BASE_CONFIG)

    def test_has_global_template(self):
        self.assertTrue(self.templates.has_template('greeting'))

    def test_has_module_template(self):
        self.assertTrue(self.templates.has_template('module/task_planner/user'))

    def test_missing_template(self):
        self.assertFalse(self.templates.has_template('missing'))
        self.assertFalse(self.templates.has_template('module/missing/user'))
        self.assertFalse(self.templates.has_template('module/task_planner/missing'))


class ListTemplatesTest(unittest.TestCase):
    def test_list_templates(self):
        templates = PromptTemplates.from_config(BASE_CONFIG)
        self.assertCountEqual(
            [
                'header',
                'common_blocks',
                'greeting',
                'with_include',
                'with_import',
                'module/task_planner/system',
                'module/task_planner/user',
            ],
            templates.list_templates(),
        )


class UpdateConfigTest(unittest.TestCase):
    @staticmethod
    def _make_templates():
        return PromptTemplates.from_config({
            'template': {'a': 'A'},
            'module': {'m1': {'template': {'user': 'U1'}}},
        })

    def test_update_config_merges_one_layer(self):
        templates = self._make_templates()
        templates.update_config({
            'template': {'a': 'A2', 'b': 'B'},
            'module': {
                'm1': {'template': {'user': 'U2'}},
                'm2': {'template': {'user': 'M2'}},
            },
        })
        self.assertEqual('A2', templates.render_template('a'))
        self.assertEqual('B', templates.render_template('b'))
        self.assertEqual('U2', templates.render_template('module/m1/user'))
        self.assertEqual('M2', templates.render_template('module/m2/user'))

    def test_update_config_replaces_same_module_config(self):
        templates = self._make_templates()
        templates.update_config({'module': {'m1': {'template': {}}}})
        self.assertFalse(templates.has_template('module/m1/user'))

    def test_update_config_invalidates_cached_template(self):
        templates = self._make_templates()
        self.assertEqual('A', templates.render_template('a'))
        templates.update_config({'template': {'a': 'A2'}})
        self.assertEqual('A2', templates.render_template('a'))

    def test_update_config_empty_dict(self):
        templates = self._make_templates()
        templates.update_config({})
        self.assertEqual('A', templates.render_template('a'))


class TemplateReferenceTest(unittest.TestCase):
    def setUp(self):
        self.templates = PromptTemplates.from_config(BASE_CONFIG)

    def test_include_global_template(self):
        self.assertEqual('HEADER:World', self.templates.render_template(
            'with_include', name='World'))

    def test_import_macro(self):
        self.assertEqual('Hi World', self.templates.render_template(
            'with_import', name='World'))

    def test_module_template_references_global_template(self):
        self.assertEqual(
            'Planner system (HEADER)',
            self.templates.render_template('module/task_planner/system'),
        )


class RenderErrorTest(unittest.TestCase):
    def test_missing_template_raises(self):
        templates = PromptTemplates.from_config(BASE_CONFIG)
        with self.assertRaises(jinja2.TemplateNotFound):
            templates.render_template('missing')


class LLMApplicationIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.app = LLMApplication(None, config_dict=BASE_CONFIG)

    def test_render_template_merges_vars_and_kwargs(self):
        self.app.vars['name'] = 'Vars'
        self.assertEqual('Hello, Vars!', self.app.render_template('greeting'))
        self.assertEqual('Hello, Kw!', self.app.render_template('greeting', name='Kw'))

    def test_has_template_delegates(self):
        self.assertTrue(self.app.has_template('module/task_planner/user'))
        self.assertFalse(self.app.has_template('missing'))

    def test_module_template_render(self):
        self.assertEqual('Plan: build', self.app.render_template(
            'module/task_planner/user', task='build'))


if __name__ == '__main__':
    unittest.main()

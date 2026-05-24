import os
import streamlit.components.v1 as components
from pathlib import Path

# Create a _RELEASE constant. We'll set this to False while we're developing
# the component, and True when we're ready to package and distribute it.
_RELEASE = True

# Declare a Streamlit component. `declare_component` returns a function
# that is used to create instances of the component.
if not _RELEASE:
    # If we're not in release mode, specify the URL of the local dev server
    _component_func = components.declare_component(
        "interactive_timeline",
        url="http://localhost:3001",
    )
else:
    # When we're distributing a production build, specify the absolute
    # path to the directory containing the web frontend code.
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    _component_func = components.declare_component("interactive_timeline", path=parent_dir)

def render_custom_timeline(groups, items, options=None, key=None):
    """
    Renders an interactive timeline component.

    Parameters
    ----------
    groups: list of dict
        [{'id': 'Berth1', 'content': 'Berth 1'}, ...]
    items: list of dict
        [{'id': 'V1', 'group': 'Berth1', 'content': 'Vessel 1', 'start': '2023-10-01T10:00', 'end': '...'}, ...]
    options: dict
        Additional vis-timeline options.
    key: str or None
        An optional key that uniquely identifies this component.

    Returns
    -------
    dict
        A dictionary containing the drag-and-drop event payload if a user moves an item.
    """
    if options is None:
        options = {}

    component_value = _component_func(
        groups=groups,
        items=items,
        options=options,
        key=key,
        default=None
    )

    return component_value

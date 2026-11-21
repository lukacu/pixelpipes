import os
import contextlib
import pickle
import typing

import numpy as np

from pixelpipes import Engine, Pipeline
from pixelpipes.graph import Node, NodeException, Output, Reference

@contextlib.contextmanager
def change_environment(*remove, **update):
    """
    Temporarily updates the ``os.environ`` dictionary in-place and restores it upon exit.

    Args:
        remove: Environment variables to remove.
        update: Dictionary of environment variables and values to add/update.
    """
    env = os.environ
    update = update or {}
    remove = remove or []

    # List of environment variables being updated or removed.
    stomped = (set(update.keys()) | set(remove)) & set(env.keys())
    # Environment variables and values to restore on exit.
    update_after = {k: env[k] for k in stomped}
    # Environment variables and values to remove on exit.
    remove_after = frozenset(k for k in update if k not in env)

    try:
        env.update(update)
        [env.pop(k, None) for k in remove]
        yield
    finally:
        env.update(update_after)
        [env.pop(k) for k in remove_after]

class Counter(object):
    """Object based counter, each time it is called it returns a value greater by 1"""

    def __init__(self):
        self._i = 0

    def __call__(self) -> int:
        self._i += 1
        return self._i

class PersistentDict:
    """ A dictionary interface to a folder, with memory caching.
    """

    def __init__(self, root: str):
        """Initializes a new persistent dict

        Args:
            root (str): Root folder
        """

        super().__init__()
        self._root = root
        self._memory = {}
        os.makedirs(self._root, exist_ok=True)

    def _filename(self, key: str) -> str:
        """Generates a filename for the given object key.

        Args:
            key (str): Cache key, a single string

        Returns:
            str: Relative path as a string
        """
        return os.path.join(self._root, key)

    def __getitem__(self, key: str) -> typing.Any:
        """Retrieves an image from cache. If it does not exist, a KeyError is raised

        Args:
            key (str): Key of the item

        Raises:
            KeyError: Entry does not exist or cannot be retrieved
            PickleError: Unable to 

        Returns:
            typing.Any: item value
        """

        if key in self._memory:
            return self._memory[key]

        filename = self._filename(key)

        if not os.path.isfile(filename):
            raise KeyError("Unknown key")
        try:
            with open(filename, mode="br") as filehandle:
                data = pickle.load(filehandle)
                self._memory[key] = data
                return data
        except pickle.PickleError as e:
            raise KeyError(e)

    def __setitem__(self, key: str, value: typing.Any) -> None:
        """Sets an item for given key

        Args:
            key (str): Item key
            value (typing.Any): Item value

        """
        filename = self._filename(key)

        self._memory = value

        try:
            with open(filename, "wb") as filehandle:
                pickle.dump(value, filehandle)
        except Exception as e:
            print("Unable to cache resource: {}".format(e))
            # Delete the file if it was not possible to cache the resource
            try:
                os.unlink(filename)
            except IOError:
                pass

    def __delitem__(self, key: str) -> None:
        """Operator for item deletion.

        Args:
            key (str): Key of object to remove
        """
        try:
            filename = self._filename(key)

            try:
                if key in self._memory:
                    del self._memory[key]

                os.unlink(filename)
            except IOError:
                pass
        except KeyError:
            pass

    def __contains__(self, key: str) -> bool:
        """Magic method, does the cache include an item for a given key.

        Args:
            key (str): Item key

        Returns:
            bool: True if object exists for a given key
        """
        filename = self._filename(key)
        return os.path.isfile(filename)

def find_nodes(module=None):
    """Find public node classes exposed by a module.

    Args:
        module: Module to inspect. Defaults to the top-level ``pixelpipes``
            package.

    Returns:
        list: Visible subclasses of :class:`pixelpipes.graph.Node`.
    """

    from pixelpipes.graph import Node
    import inspect

    if module is None:
        import pixelpipes
        module = pixelpipes

    nodes = []

    for name in dir(module):
        if name.startswith("_"):
            continue
        member = getattr(module, name)
        if inspect.isclass(member) and issubclass(member, Node) and not member.hiddend():
            nodes.append(member)

    return nodes

def _generate_outputs(out):
    from collections.abc import Mapping, Sequence
    if out is None:
        # Perhaps output nodes were defined explicitly, leave this for compiler to find out
        pass
    elif isinstance(out, Mapping):
        for k, v in out.items():
            if not isinstance(v, Node) and not isinstance(v, Reference):
                raise NodeException("Output not a node")
            Output(v, k)
    elif isinstance(out, Sequence):
        for v in out:
            if not isinstance(v, Node) and not isinstance(v, Reference):
                raise NodeException("Output not a node") 
            Output(v, "default")
    elif isinstance(out, Node) or isinstance(out, Reference):
            Output(out, "default")
    else:
        raise NodeException("Output not a node") 

def graph(constructor):
    """Decorate a graph factory and return its uncompiled graph."""

    from pixelpipes.graph import Graph
    
    def wrapper(*args, **kwargs):
        with Graph() as builder:
            _generate_outputs(constructor(*args, **kwargs))
        return builder

    return wrapper

def pipeline(variables=None, debug=False, profiling=False):
    """Decorate a graph factory and compile each resulting graph.

    Args:
        variables: Values for compiler variables, keyed by name.
        debug: Print compiler diagnostics.
        profiling: Collect per-operation execution timings.
    """
    from pixelpipes.compiler import Compiler
    from pixelpipes.graph import Graph

    def inner(constructor):
        def wrapper(*args, **kwargs):
            with Graph() as builder:
                _generate_outputs(constructor(*args, **kwargs))
            return Compiler(debug=debug, profiling=profiling).build(
                builder, variables=variables)

        return wrapper
    return inner

def collage(pipeline: Pipeline, index: int, rows: int, columns: int, offset: typing.Optional[int] = 0) -> np.ndarray:
    """Render selected pipeline output samples into a tiled image collage."""
    outputs = pipeline.outputs

    assert rows > 0 and columns > 0
    assert offset >= 0
    assert index >= 0 and index < len(outputs)

    engine = Engine(pipeline, batch_size=1, first_index=offset + 1)

    image = None
    for i in range(rows):
        column = []
        for j in range(columns):
            sample = engine.next_batch()
            sample = [value[0] for value in sample]
            column.append(sample[index].transpose(1, 2, 0))
        column = np.concatenate(column, 1)
        image = column if image is None else np.concatenate((image, column), 0)

    return image

def limit(pipeline: Pipeline, field: typing.Union[int, str]):
    """Returns a bounded generator for the pipeline, in every iteration a given field
    value is compared to the current sample number, if the value is reached or supassed
    the generation is interrupted.

    Args:
        pipeline (Pipeline): Original pipeline
        property (typing.Union[int, str]): Either field label or field index

    Yields:
        Tuple: Sample from a pipeline sequence.
    """
    if isinstance(field, str):
        j = pipeline.outputs.index(field)
    else:
        j = field
    assert j >= 0 and j < len(pipeline.outputs)
    i = 1
    for sample in pipeline:
        yield sample
        if sample[j] == i:
            break
        i += 1

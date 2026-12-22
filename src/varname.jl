# An argument that holds no observation: `missing`, or an empty positional or keyword splat.
_isabsent(x) = x === missing || x === () || x === (;)

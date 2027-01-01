# NumPy pickle wire check

Run the fixture generator for each target framework. Verify its output with the Python environment that has NumPy 2.5.4 installed.

```text
dotnet run --project test/oracle/PickleWire/PickleWire.csproj -f net8.0 -c Release -- <scratch>/net8
python test/oracle/PickleWire/verify_wire.py <scratch>/net8
dotnet run --project test/oracle/PickleWire/PickleWire.csproj -f net10.0 -c Release -- <scratch>/net10
python test/oracle/PickleWire/verify_wire.py <scratch>/net10
```

The verifier loads only generated fixtures. It checks protocol 2 opcodes, Python array and scalar classes, payload bits and layout, dtype fields and title aliases, and masked array state.

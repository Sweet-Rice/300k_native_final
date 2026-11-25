package ad.scrambler.proof;

import ghidra.pcode.emu.PcodeEmulationCallbacks;
import ghidra.pcode.emu.PcodeThread;
import ghidra.program.model.address.AddressSpace;
import ghidra.program.model.pcode.PcodeOp;
import java.util.ArrayList;
import java.util.List;

/** Observes real accesses while retaining every Ghidra default callback. */
public final class MemoryTrace implements PcodeEmulationCallbacks<byte[]> {
    public record Access(String space, long offset, int size, long value) {}

    public final List<Access> loads = new ArrayList<>();
    public final List<Access> stores = new ArrayList<>();

    private static long littleEndian(byte[] bytes) {
        long value = 0;
        for (int i = 0; i < bytes.length; i++) {
            value |= (bytes[i] & 0xffL) << (8 * i);
        }
        return value;
    }

    @Override
    public void beforeLoad(PcodeThread<byte[]> thread, PcodeOp op,
            AddressSpace space, byte[] offset, int size) {
        loads.add(new Access(space.getName(), littleEndian(offset), size, 0));
    }

    @Override
    public void afterStore(PcodeThread<byte[]> thread, PcodeOp op,
            AddressSpace space, byte[] offset, int size, byte[] value) {
        stores.add(new Access(space.getName(), littleEndian(offset), size, littleEndian(value)));
    }
}
